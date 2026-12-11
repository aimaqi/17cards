from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.nn.export import PolicyOnly


@dataclass
class AnchorEntry:
    policy_id: int
    generation: int
    policy: PolicyOnly


class LeaguePool:
    """SPEC Section 4.2 Opponent Pool: 70% all-current, 20% 1 frozen seat, 10% 2 frozen seats.

    Keeps up to `max_recent_anchors` (default 8) frozen BF16 PolicyOnly snapshots resident
    (8 x 5.1 MiB = 40.8 MiB VRAM on RTX 5080) plus preserves initial anchor for progress tracking.
    """

    def __init__(
        self,
        device: torch.device | str = "cuda",
        max_recent_anchors: int = 8,
        snapshot_interval: int = 50,
        active_anchors_per_gen: int = 2,
        seed: int = 4242,
    ) -> None:
        self.device = torch.device(device)
        self.max_recent_anchors = int(max_recent_anchors)
        self.snapshot_interval = int(snapshot_interval)
        self.active_anchors_per_gen = max(1, int(active_anchors_per_gen))
        self._rng = np.random.default_rng(seed)
        self._next_pid = 1
        self.initial_anchor: AnchorEntry | None = None
        self.recent_anchors: List[AnchorEntry] = []

    def add_anchor(self, policy: PolicyOnly, generation: int) -> int:
        pid = self._next_pid
        self._next_pid += 1
        pol = policy.to(self.device)
        pol.eval()
        for p in pol.parameters():
            p.requires_grad_(False)
        entry = AnchorEntry(policy_id=pid, generation=generation, policy=pol)
        if self.initial_anchor is None:
            self.initial_anchor = entry
        self.recent_anchors.append(entry)
        if len(self.recent_anchors) > self.max_recent_anchors:
            self.recent_anchors.pop(0)
        return pid

    def build_policy_map(self, current_policy: PolicyOnly) -> Dict[int, PolicyOnly]:
        pmap: Dict[int, PolicyOnly] = {0: current_policy}
        for a in self.recent_anchors:
            pmap[a.policy_id] = a.policy
        return pmap

    def build_generation_plan(
        self,
        num_episodes: int,
        rule_id: str,
        next_episode_id: int,
    ) -> tuple[List[_ddz_cpp.EpisodeSpec], int]:
        """Build fixed generation episode plan with seat-level frozen opponents (SPEC Section 4.2).

        To avoid fragmenting every ply across all 8 frozen anchors simultaneously, each generation
        samples `active_anchors_per_gen` distinct anchors uniformly from the pool; across generations
        the marginal opponent distribution remains strictly uniform over all stored anchors.
        """
        use_pool = len(self.recent_anchors) >= 2
        if use_pool:
            anchor_pids = [a.policy_id for a in self.recent_anchors]
            k_active = min(self.active_anchors_per_gen, len(anchor_pids))
            active_pids = self._rng.choice(anchor_pids, size=k_active, replace=False).tolist()
        else:
            active_pids = []

        plan: List[_ddz_cpp.EpisodeSpec] = []
        ep_id = int(next_episode_id)
        for _ in range(num_episodes):
            seed = int(self._rng.integers(1, 2**62, dtype=np.int64))
            seat_pol = [0, 0, 0]
            if use_pool:
                u = float(self._rng.random())
                if u < 0.70:
                    n_frozen = 0
                elif u < 0.90:
                    n_frozen = 1
                else:
                    n_frozen = 2
                if n_frozen > 0:
                    chosen_seats = self._rng.choice(3, size=n_frozen, replace=False)
                    for s in chosen_seats:
                        seat_pol[int(s)] = int(self._rng.choice(active_pids))
            plan.append(_ddz_cpp.EpisodeSpec(ep_id, seed, rule_id, seat_pol))
            ep_id += 1
        return plan, ep_id
