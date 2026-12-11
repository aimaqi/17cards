from __future__ import annotations

import copy
from dataclasses import dataclass
import os
import time
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ddz import _ddz_cpp
from ddz.env.types import ActorBatch, CSR
from ddz.nn.export import PolicyOnly
from ddz.obs.csr import segment_log_softmax, segment_owner


@dataclass
class TrainBatch:
    cards: torch.Tensor           # uint8 [N, 7, 15]
    public: torch.Tensor          # uint8 [N, 109]
    hist: torch.Tensor            # uint8 [N, H, 20]
    mask: torch.Tensor            # bool [N, H]
    private: torch.Tensor         # uint8 [N, 3, 15]
    belief_targets: torch.Tensor  # uint8 [N, 15, 3]
    legal_rec: torch.Tensor       # uint8 [A, 19]
    offsets: torch.Tensor         # int32 [N + 1]
    picks: torch.Tensor           # int32 [N]
    old_logp: torch.Tensor        # float32 [N]
    targets: torch.Tensor         # int64 [N]
    seats: torch.Tensor           # uint8 [N]
    episode_ids: torch.Tensor     # int64 [N]
    redeal_idxs: torch.Tensor     # int64 [N]

    # Generation metadata
    num_episodes: int
    num_liveness_faults: int
    total_redeals: int
    total_decisions_all_seats: int
    total_springs: int
    total_bombs: int
    total_rockets: int

    @property
    def num_rows(self) -> int:
        return int(self.cards.shape[0])

    @property
    def total_actions(self) -> int:
        return int(self.legal_rec.shape[0])


@dataclass
class CollectStats:
    num_episodes: int
    num_rows: int
    total_decisions_all_seats: int
    total_actions: int
    num_liveness_faults: int
    total_redeals: int
    total_springs: int
    total_bombs: int
    total_rockets: int
    wall_s: float
    gather_s: float
    infer_s: float
    step_s: float
    replay_s: float
    infer_batches: int


def _sample_from_logits_t1(
    logits: torch.Tensor,
    offsets: torch.Tensor,
    owner: torch.Tensor,
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact temperature=1.0 Gumbel-max sampling using pre-drawn uniform u[A] (torch.compile safe)."""
    log_probs = segment_log_softmax(logits.float(), offsets, owner=owner)
    B = offsets.shape[0] - 1
    A = logits.shape[0]

    gumbel = -torch.log(-torch.log(u))
    perturbed = log_probs + gumbel

    seg_max = torch.full((B,), float("-inf"), device=logits.device, dtype=torch.float32)
    seg_max.scatter_reduce_(0, owner, perturbed, reduce="amax", include_self=True)

    is_max = perturbed == seg_max[owner]
    idx = torch.arange(A, device=logits.device, dtype=torch.int64)
    cand_idx = torch.where(is_max, idx, torch.full_like(idx, A))
    global_pick = torch.full((B,), A, device=logits.device, dtype=torch.int64)
    global_pick.scatter_reduce_(0, owner, cand_idx, reduce="amin", include_self=True)

    local_pick = (global_pick - offsets[:-1].to(torch.int64)).to(torch.int32)
    picked_logp = log_probs[global_pick]
    return local_pick, picked_logp


class Collector:
    """Single-process collector pairing C++17 EnvPool threads with compiled RTX 5080 BF16 inference."""

    def __init__(
        self,
        num_threads: int = 12,
        envs_per_thread: int = 32,
        pin_cores: bool = True,
        device: torch.device | str = "cuda",
        use_bf16: bool = True,
        use_compile: bool = False,
        infer_max_states: int = 2048,
        infer_max_actions: int = 131072,
        seed: int = 1000,
    ) -> None:
        self.pool = _ddz_cpp.EnvPool(num_threads, envs_per_thread, pin_cores)
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.use_compile = bool(
            use_compile
            and self.device.type == "cuda"
            and not os.environ.get("DDZ_NO_COMPILE")
        )
        self.infer_max_states = int(infer_max_states)
        self.infer_max_actions = int(infer_max_actions)
        self.sample_gen = torch.Generator(device=self.device).manual_seed(int(seed))

        # Persistent single compiled PolicyOnly runner reused across generations & league anchors
        # via in-place GPU parameter copy (0.05 ms) with zero recompilation!
        self._runner: PolicyOnly | None = None
        self._runner_params: list[torch.Tensor] = []
        self._runner_fn = None
        self._runner_loaded_pid: int | None = None
        self._runner_gen_tag: int = 0

    def _ensure_runner(self, template: PolicyOnly) -> None:
        if self._runner is not None and self._runner.cfg == template.cfg:
            return
        runner = copy.deepcopy(template).to(self.device)
        runner.eval()
        for p in runner.parameters():
            p.requires_grad_(False)
        self._runner = runner
        self._runner_params = list(runner.parameters())
        self._runner_loaded_pid = None

        use_bf16 = self.use_bf16

        def _infer_and_sample(
            cards: torch.Tensor,
            pub: torch.Tensor,
            hist: torch.Tensor,
            mask: torch.Tensor,
            rec: torch.Tensor,
            off: torch.Tensor,
            u: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            obs = ActorBatch(cards=cards, public=pub, hist=hist, mask=mask)
            csr = CSR(rec=rec, offsets=off)
            owner = segment_owner(off, total_actions=rec.shape[0])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = runner.act_logits(obs, csr, owner=owner)
            return _sample_from_logits_t1(logits, off, owner, u)

        self._runner_fn = (
            torch.compile(_infer_and_sample, dynamic=True)
            if self.use_compile
            else _infer_and_sample
        )

    def _load_runner_weights(self, pol: PolicyOnly, cache_key: tuple[int, int]) -> None:
        if self._runner_loaded_pid == cache_key:
            return
        with torch.no_grad():
            for dst, src in zip(self._runner_params, pol.parameters()):
                dst.copy_(src, non_blocking=True)
        self._runner_loaded_pid = cache_key

    @torch.inference_mode()
    def _infer_policy_batch_gpu(
        self,
        policy: PolicyOnly,
        pid: int,
        b: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = int(b["cards"].shape[0])
        offsets_np: np.ndarray = b["offsets"]
        dev = self.device

        if self.use_compile:
            self._ensure_runner(policy)
            self._load_runner_weights(policy, (self._runner_gen_tag, pid))

        picks_parts: list[torch.Tensor] = []
        logps_parts: list[torch.Tensor] = []

        # Microbatch along state boundaries to honor VRAM caps on huge-action batches
        pos = 0
        while pos < B:
            end = pos + 1
            a0 = int(offsets_np[pos])
            while end < B and (end - pos) < self.infer_max_states:
                if int(offsets_np[end + 1]) - a0 > self.infer_max_actions:
                    break
                end += 1
            a1 = int(offsets_np[end])
            A = a1 - a0

            cards_t = torch.from_numpy(b["cards"][pos:end]).to(dev, non_blocking=True)
            pub_t = torch.from_numpy(b["public"][pos:end]).to(dev, non_blocking=True)
            hist_t = torch.from_numpy(b["hist"][pos:end]).to(dev, non_blocking=True)
            mask_t = torch.from_numpy(b["mask"][pos:end]).to(dev, non_blocking=True)
            if policy.cfg.uses_gru and dev.type == "cuda":
                h_pad = (-int(hist_t.shape[1])) & 31
                if h_pad:
                    hist_t = F.pad(hist_t, (0, 0, 0, h_pad))
                    mask_t = F.pad(mask_t, (0, h_pad))
            rec_t = torch.from_numpy(b["legal_rec"][a0:a1]).to(dev, non_blocking=True)
            off_t = torch.from_numpy((offsets_np[pos : end + 1] - a0).astype(np.int32)).to(
                dev, non_blocking=True
            )
            u = torch.empty(A, device=dev, dtype=torch.float32).uniform_(
                1e-7, 1.0 - 1e-7, generator=self.sample_gen
            )

            if self.use_compile:
                local_pick, picked_logp = self._runner_fn(
                    cards_t, pub_t, hist_t, mask_t, rec_t, off_t, u
                )
            else:
                obs = ActorBatch(cards=cards_t, public=pub_t, hist=hist_t, mask=mask_t)
                csr = CSR(rec=rec_t, offsets=off_t)
                owner = segment_owner(off_t, total_actions=A)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    logits = policy.act_logits(obs, csr, owner=owner)
                local_pick, picked_logp = _sample_from_logits_t1(logits, off_t, owner, u)

            picks_parts.append(local_pick)
            logps_parts.append(picked_logp)
            pos = end

        if len(picks_parts) == 1:
            return picks_parts[0], logps_parts[0]
        return torch.cat(picks_parts, dim=0), torch.cat(logps_parts, dim=0)

    def collect(
        self,
        plan: Sequence[_ddz_cpp.EpisodeSpec],
        policies: Mapping[int, PolicyOnly],
        full_history: bool = True,
        hist_cap: int = 16,
        redeal_zero_bootstrap: bool = True,
    ) -> tuple[TrainBatch, CollectStats]:
        t_start = time.perf_counter()
        gather_s = 0.0
        infer_s = 0.0
        step_s = 0.0
        infer_batches = 0

        # Bump generation tag so pid=0 weights are always refreshed on first ply of each generation
        self._runner_gen_tag += 1
        self._runner_loaded_pid = None

        self.pool.reset_generation(list(plan))

        while not self.pool.is_done():
            t0 = time.perf_counter()
            batches = self.pool.gather_batches(full_history, hist_cap)
            t1 = time.perf_counter()
            gather_s += t1 - t0
            if not batches:
                break

            all_slots = []
            all_seats = []
            all_picks_gpu = []
            all_logps_gpu = []

            t_inf0 = time.perf_counter()
            # Enqueue all policy batches asynchronously on GPU before a single D2H sync per ply
            for b in batches:
                pid = int(b["policy_id"])
                pol = policies[pid]
                picks_g, logps_g = self._infer_policy_batch_gpu(pol, pid, b)
                all_slots.append(b["slot_ids"])
                all_seats.append(b["seats"])
                all_picks_gpu.append(picks_g)
                all_logps_gpu.append(logps_g)
                infer_batches += 1

            picks_cat_gpu = all_picks_gpu[0] if len(all_picks_gpu) == 1 else torch.cat(all_picks_gpu)
            logps_cat_gpu = all_logps_gpu[0] if len(all_logps_gpu) == 1 else torch.cat(all_logps_gpu)
            pick_cat = picks_cat_gpu.cpu().numpy()
            logp_cat = logps_cat_gpu.cpu().numpy()
            t_inf1 = time.perf_counter()
            infer_s += t_inf1 - t_inf0

            slot_cat = np.concatenate(all_slots) if len(all_slots) > 1 else all_slots[0]
            seat_cat = np.concatenate(all_seats) if len(all_seats) > 1 else all_seats[0]

            t_st0 = time.perf_counter()
            self.pool.step_batches(slot_cat, seat_cat, pick_cat, logp_cat)
            t_st1 = time.perf_counter()
            step_s += t_st1 - t_st0

        t_rep0 = time.perf_counter()
        raw = self.pool.build_train_batch(full_history, hist_cap, redeal_zero_bootstrap)
        t_rep1 = time.perf_counter()
        replay_s = t_rep1 - t_rep0
        wall_s = t_rep1 - t_start

        batch = TrainBatch(
            cards=torch.from_numpy(raw["cards"]),
            public=torch.from_numpy(raw["public"]),
            hist=torch.from_numpy(raw["hist"]),
            mask=torch.from_numpy(raw["mask"]),
            private=torch.from_numpy(raw["private"]),
            belief_targets=torch.from_numpy(raw["belief_targets"]),
            legal_rec=torch.from_numpy(raw["legal_rec"]),
            offsets=torch.from_numpy(raw["offsets"]),
            picks=torch.from_numpy(raw["picks"]),
            old_logp=torch.from_numpy(raw["old_logp"]),
            targets=torch.from_numpy(raw["targets"]),
            seats=torch.from_numpy(raw["seats"]),
            episode_ids=torch.from_numpy(raw["episode_ids"]),
            redeal_idxs=torch.from_numpy(raw["redeal_idxs"].astype(np.int64)),
            num_episodes=int(raw["num_episodes"]),
            num_liveness_faults=int(raw["num_liveness_faults"]),
            total_redeals=int(raw["total_redeals"]),
            total_decisions_all_seats=int(raw["total_decisions_all_seats"]),
            total_springs=int(raw["total_springs"]),
            total_bombs=int(raw["total_bombs"]),
            total_rockets=int(raw["total_rockets"]),
        )

        stats = CollectStats(
            num_episodes=batch.num_episodes,
            num_rows=batch.num_rows,
            total_decisions_all_seats=batch.total_decisions_all_seats,
            total_actions=batch.total_actions,
            num_liveness_faults=batch.num_liveness_faults,
            total_redeals=batch.total_redeals,
            total_springs=batch.total_springs,
            total_bombs=batch.total_bombs,
            total_rockets=batch.total_rockets,
            wall_s=wall_s,
            gather_s=gather_s,
            infer_s=infer_s,
            step_s=step_s,
            replay_s=replay_s,
            infer_batches=infer_batches,
        )
        return batch, stats
