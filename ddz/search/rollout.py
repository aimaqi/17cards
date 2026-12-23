from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from ddz import _ddz_search_cpp
from ddz.env.types import ActionKind, ActorBatch, CSR, PolicyView
from ddz.nn.export import PolicyOnly
from ddz.nn.history_cache import HistoryCache
from ddz.obs.csr import segment_owner
from ddz.search.styles import response_logits


def _deterministic_gumbel_sample(
    logits: torch.Tensor,
    offsets: torch.Tensor,
    step_seeds: np.ndarray,
    temperature: float,
    owner: torch.Tensor | None = None,
) -> np.ndarray:
    """Vectorized GPU Gumbel-max sampling using deterministic per-(world, ply, seat) CRN seeds.

    Zero Python loops, zero logit D2H copy; guarantees candidate `a` and baseline `a_0`
    share identical continuation random streams in every world `w`.
    """
    B = offsets.shape[0] - 1
    A = logits.shape[0]
    x = logits.float()
    if owner is None:
        owner = segment_owner(offsets, total_actions=A)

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
        # The normalizer is constant within a row and cannot change argmax.
        score = x / float(temperature) + gumbel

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
    incremental_gru: bool = True,
    kept_lead: np.ndarray | None = None,
    farmer_temperature: float | None = None,
    farmer_styles: np.ndarray | None = None,
    early_loss: np.ndarray | None = None,
    counter_bomb: np.ndarray | None = None,
) -> Tuple[bool, np.ndarray]:
    """Run C++ batched parallel IS-Rollout for W worlds x K candidates under hard deadline.

    Returns (completed, scores[W, K] int64). If deadline hits mid-batch, returns (False, empty).
    """
    W = int(worlds.shape[0])
    K = int(cand_matrix.shape[0])
    if farmer_styles is not None:
        if (not view.public[15] or farmer_styles.shape != (W, 2)
                or not np.isfinite(farmer_styles).all() or (np.abs(farmer_styles) > 1).any()):
            raise ValueError("Expected two farmer styles per landlord world")
    for events in (early_loss, counter_bomb):
        if events is None:
            continue
        if (not view.public[15] or events.shape != (W, K) or events.dtype != np.bool_
                or not events.flags.c_contiguous):
            raise ValueError("Expected a landlord root and a contiguous boolean [W,K] buffer")
        events.fill(False)
    if kept_lead is not None:
        if (not view.public[15] or not view.public[22] or kept_lead.shape != (W, K)
                or kept_lead.dtype != np.bool_ or not kept_lead.flags.c_contiguous):
            raise ValueError("Expected a landlord lead and a contiguous boolean [W,K] buffer")
        kept_lead.fill(True)
    if min(max_states_per_forward, max_actions_per_forward, num_threads) <= 0:
        raise ValueError("Positive rollout limits required")
    if W == 0 or K == 0:
        return True, np.zeros((W, K), dtype=np.int64)
    if _ddz_search_cpp.steady_clock_ns() >= deadline_ns:
        return False, np.empty((0, K), dtype=np.int64)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full_history = continuation_policy.cfg.uses_gru
    cache = HistoryCache(continuation_policy, W * K) if full_history and incremental_gru else None
    turn = 0

    engine = _ddz_search_cpp.BatchedRollout(num_threads)
    engine.init(
        view.seat, view.cards, view.public, view.hist, view.mask,
        cand_matrix, worlds, int(base_seed),
    )

    while not engine.all_done():
        if _ddz_search_cpp.steady_clock_ns() >= deadline_ns:
            return False, np.empty((0, K), dtype=np.int64)

        # All active trajectories advance in lockstep. After each observer's
        # first turn exactly three public events have arrived since its last one.
        suffix = cache is not None and turn >= 3
        b = engine.gather(full_history and not suffix, 3 if suffix else 16)
        B = int(b["cards"].shape[0])
        if B == 0:
            raise RuntimeError("No active trajectories in an incomplete rollout")
        if cache is not None:
            b["slot_ids"] = b["traj_ids"]
            b["seats"] = np.full(B, (view.seat + 1 + turn) % 3, dtype=np.int32)
            start = view.hist_len + 1 + turn - 3 if suffix else 0
            b["hist_start"] = np.full(B, start, dtype=np.int32)

        offsets_np: np.ndarray = b["offsets"]
        picks_all = np.empty(B, dtype=np.int32)

        # On landlord roots the first two plies of each cycle are the farmers.
        temp = (farmer_temperature if farmer_temperature is not None and view.public[15]
                and turn % 3 != 2 else temperature)
        pos = 0
        while pos < B:
            if _ddz_search_cpp.steady_clock_ns() >= deadline_ns:
                return False, np.empty((0, K), dtype=np.int64)
            a0 = int(offsets_np[pos])
            end = min(pos + max_states_per_forward, B)
            if int(offsets_np[end]) - a0 > max_actions_per_forward:
                end = max(pos + 1, int(offsets_np.searchsorted(a0 + max_actions_per_forward, side="right")) - 1)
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
            owner = segment_owner(off_t, total_actions=a1 - a0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                vec = cache.update(obs, b, slice(pos, end)) if cache is not None else None
                logits = continuation_policy.act_logits(obs, csr, owner=owner, hist_vec=vec)

            if farmer_styles is not None and turn % 3 != 2:
                # Keep each seat's style fixed across all candidates and plies.
                worlds_idx = b["traj_ids"][pos:end] // K
                styles = torch.as_tensor(farmer_styles[worlds_idx, turn % 3], device=device)
                logits = response_logits(logits, pub_t, rec_t, owner, styles)
            picks_all[pos:end] = _deterministic_gumbel_sample(
                logits, off_t, b["step_seeds"][pos:end], temperature=temp, owner=owner
            )
            pos = end

        # NaN rows can produce an out-of-segment argmax. Never submit an
        # invalid pick to a native worker or accept part of such a batch.
        if (picks_all < 0).any() or (picks_all >= np.diff(offsets_np)).any():
            return False, np.empty((0, K), dtype=np.int64)
        if early_loss is not None and turn < 2:
            n = b["legal_rec"][offsets_np[:-1] + picks_all, 18]
            early_loss.reshape(-1)[b["traj_ids"][n == b["public"][:, 23]]] = True
        if counter_bomb is not None and turn < 2:
            # Relative seat of the landlord is 2 then 1. Only count a bomb
            # directly over our play, never a farmer leading or covering a partner.
            facing = b["public"][:, 21-turn].astype(bool)
            kind = b["legal_rec"][offsets_np[:-1] + picks_all, 15]
            bomb = (kind == ActionKind.BOMB) | (kind == ActionKind.ROCKET)
            counter_bomb.reshape(-1)[b["traj_ids"][facing & bomb]] = True
        if kept_lead is not None and turn < 2:
            # C++ trajectory id = world*K + candidate, including skipped terminals.
            played = b["legal_rec"][offsets_np[:-1] + picks_all, 18] != 0
            kept_lead.reshape(-1)[b["traj_ids"][played]] = False
        engine.step(b["traj_ids"], picks_all)
        turn += 1

    if _ddz_search_cpp.steady_clock_ns() >= deadline_ns:
        return False, np.empty((0, K), dtype=np.int64)
    return True, engine.root_scores().copy()
