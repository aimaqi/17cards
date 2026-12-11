from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Mapping, Sequence

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.env.types import ActorBatch, CSR
from ddz.nn.export import PolicyOnly
from ddz.obs.csr import segment_sample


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


class Collector:
    """Single-process collector pairing C++17 EnvPool threads with batched RTX 5080 BF16 forward."""

    def __init__(
        self,
        num_threads: int = 12,
        envs_per_thread: int = 32,
        pin_cores: bool = True,
        device: torch.device | str = "cuda",
        use_bf16: bool = True,
        infer_max_states: int = 512,
        infer_max_actions: int = 32768,
        seed: int = 1000,
    ) -> None:
        self.pool = _ddz_cpp.EnvPool(num_threads, envs_per_thread, pin_cores)
        self.device = torch.device(device)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.infer_max_states = int(infer_max_states)
        self.infer_max_actions = int(infer_max_actions)
        self.sample_gen = torch.Generator(device=self.device).manual_seed(int(seed))

    @torch.inference_mode()
    def _infer_policy_batch(
        self,
        policy: PolicyOnly,
        b: dict,
    ) -> tuple[np.ndarray, np.ndarray]:
        B = int(b["cards"].shape[0])
        offsets_np: np.ndarray = b["offsets"]
        picks_out = np.empty(B, dtype=np.int32)
        logps_out = np.empty(B, dtype=np.float32)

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

            cards_t = torch.from_numpy(b["cards"][pos:end]).to(self.device, non_blocking=True)
            pub_t = torch.from_numpy(b["public"][pos:end]).to(self.device, non_blocking=True)
            hist_t = torch.from_numpy(b["hist"][pos:end]).to(self.device, non_blocking=True)
            mask_t = torch.from_numpy(b["mask"][pos:end]).to(self.device, non_blocking=True)
            rec_t = torch.from_numpy(b["legal_rec"][a0:a1]).to(self.device, non_blocking=True)
            off_t = torch.from_numpy((offsets_np[pos : end + 1] - a0).astype(np.int32)).to(
                self.device, non_blocking=True
            )

            obs = ActorBatch(cards=cards_t, public=pub_t, hist=hist_t, mask=mask_t)
            csr = CSR(rec=rec_t, offsets=off_t)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                logits, _ = policy(obs, csr)

            # Behavior sampling strictly at temperature=1.0 (SPEC Section 1.3)
            local_pick, picked_logp = segment_sample(
                logits, off_t, temperature=1.0, generator=self.sample_gen
            )
            picks_out[pos:end] = local_pick.cpu().numpy()
            logps_out[pos:end] = picked_logp.cpu().numpy()
            pos = end

        return picks_out, logps_out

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
            all_picks = []
            all_logps = []

            t_inf0 = time.perf_counter()
            for b in batches:
                pid = int(b["policy_id"])
                pol = policies[pid]
                picks, logps = self._infer_policy_batch(pol, b)
                all_slots.append(b["slot_ids"])
                all_seats.append(b["seats"])
                all_picks.append(picks)
                all_logps.append(logps)
                infer_batches += 1
            t_inf1 = time.perf_counter()
            infer_s += t_inf1 - t_inf0

            slot_cat = np.concatenate(all_slots) if len(all_slots) > 1 else all_slots[0]
            seat_cat = np.concatenate(all_seats) if len(all_seats) > 1 else all_seats[0]
            pick_cat = np.concatenate(all_picks) if len(all_picks) > 1 else all_picks[0]
            logp_cat = np.concatenate(all_logps) if len(all_logps) > 1 else all_logps[0]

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
