from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from ddz import _ddz_search_cpp
from ddz.env.types import ActorBatch, CSR, PolicyView
from ddz.nn.export import PolicyOnly
from ddz.obs.csr import segment_log_softmax, segment_owner


def _deterministic_gumbel_sample(
    logits: torch.Tensor,
    offsets: torch.Tensor,
    step_seeds: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Vectorized GPU Gumbel-max sampling using deterministic per-(world, ply, seat) CRN seeds.

    Zero Python loops, zero logit D2H copy; guarantees candidate `a` and baseline `a_0`
    share identical continuation random streams in every world `w`.
    """
    B = offsets.shape[0] - 1
    A = logits.shape[0]
    x = logits.float()
    owner = segment_owner(offsets)

    if temperature <= 0.0:
        score = x
    else:
        # Local action index 0..K_i-1 within each segment
        local_idx = torch.arange(A, device=x.device, dtype=torch.int64) - offsets[:-1].to(torch.int64)[owner]
        # Reinterpret uint64 step_seeds as int64 bit-exact on GPU and mix with local_idx (SplitMix-style)
        seeds_i64 = torch.from_numpy(step_seeds.view(np.int64)).to(x.device, non_blocking=True)
        h = seeds_i64[owner] ^ (local_idx * (-7046029254386353131) + 5871781006564002453)
        h = (h ^ (h >> 30)) * (-4658895280553007687)
        h = (h ^ (h >> 27)) * (-7723592293110705685)
        h = h ^ (h >> 31)
        # Map lower 24 bits uniformly into (1e-7, 1 - 1e-7)
        u = ((h & 0xFFFFFF).to(torch.float32) + 0.5) * (1.0 / 16777216.0)
        u = u.clamp(1e-7, 1.0 - 1e-7)
        gumbel = -torch.log(-torch.log(u))
        score = segment_log_softmax(x / float(temperature), offsets) + gumbel

    seg_max = torch.full((B,), float("-inf"), device=x.device, dtype=torch.float32)
    seg_max.scatter_reduce_(0, owner, score, reduce="amax", include_self=True)
    idx = torch.arange(A, device=x.device, dtype=torch.int64)
    cand = torch.where(score == seg_max[owner], idx, torch.full_like(idx, A))
    gpick = torch.full((B,), A, device=x.device, dtype=torch.int64)
    gpick.scatter_reduce_(0, owner, cand, reduce="amin", include_self=True)
    return (gpick - offsets[:-1].to(torch.int64)).cpu().numpy().astype(np.int32)


@torch.inference_mode()
def run_rollout_batch(
    view: PolicyView,
    cand_matrix: np.ndarray,
    worlds: np.ndarray,
    continuation_policy: PolicyOnly,
    device: torch.device,
    base_seed: int,
    deadline_ns: int,
    temperature: float = 1.0,
    num_threads: int = 8,
    max_states_per_forward: int = 1024,
    max_actions_per_forward: int = 32768,
) -> Tuple[bool, np.ndarray]:
    """Run C++ batched parallel IS-Rollout for W worlds x K candidates under hard deadline.

    Returns (completed, scores[W, K] int64). If deadline hits mid-batch, returns (False, empty).
    """
    W = int(worlds.shape[0])
    K = int(cand_matrix.shape[0])
    if W == 0 or K == 0:
        return True, np.zeros((W, K), dtype=np.int64)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full_history = continuation_policy.cfg.uses_gru

    engine = _ddz_search_cpp.BatchedRollout(num_threads)
    engine.init(
        view.seat, view.cards, view.public, view.hist, view.mask,
        cand_matrix, worlds, int(base_seed),
    )

    while not engine.all_done():
        if _ddz_search_cpp.steady_clock_ns() >= deadline_ns:
            return False, np.empty((0, K), dtype=np.int64)

        b = engine.gather(full_history, 16)
        B = int(b["cards"].shape[0])
        if B == 0:
            break

        offsets_np: np.ndarray = b["offsets"]
        picks_all = np.empty(B, dtype=np.int32)

        pos = 0
        while pos < B:
            if _ddz_search_cpp.steady_clock_ns() >= deadline_ns:
                return False, np.empty((0, K), dtype=np.int64)
            end = pos + 1
            a0 = int(offsets_np[pos])
            while end < B and (end - pos) < max_states_per_forward:
                if int(offsets_np[end + 1]) - a0 > max_actions_per_forward:
                    break
                end += 1
            a1 = int(offsets_np[end])

            cards_t = torch.from_numpy(b["cards"][pos:end]).to(device, non_blocking=True)
            pub_t = torch.from_numpy(b["public"][pos:end]).to(device, non_blocking=True)
            hist_t = torch.from_numpy(b["hist"][pos:end]).to(device, non_blocking=True)
            mask_t = torch.from_numpy(b["mask"][pos:end]).to(device, non_blocking=True)
            rec_t = torch.from_numpy(b["legal_rec"][a0:a1]).to(device, non_blocking=True)
            off_t = torch.from_numpy((offsets_np[pos : end + 1] - a0).astype(np.int32)).to(
                device, non_blocking=True
            )

            obs = ActorBatch(cards=cards_t, public=pub_t, hist=hist_t, mask=mask_t)
            csr = CSR(rec=rec_t, offsets=off_t)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = continuation_policy(obs, csr)

            picks_all[pos:end] = _deterministic_gumbel_sample(
                logits, off_t, b["step_seeds"][pos:end], temperature=temperature
            )
            pos = end

        engine.step(b["traj_ids"], picks_all)

    return True, engine.root_scores().copy()
