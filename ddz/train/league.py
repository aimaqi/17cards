from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.env.rules import load_rule_spec
from ddz.nn.export import PolicyOnly
from ddz.obs.schema import encoder_hash


DEAL_SCHEME = "episode_permutation_v1"
P5_OFFSET = 1 << 57


def deal_seed(seed: int, episode_id: int) -> int:
    """Permute 62-bit episode IDs into [2**62, 2**63), outside legacy training seeds."""
    mask = (1 << 62) - 1
    if not 0 <= episode_id <= mask:
        raise ValueError("episode_id outside 62-bit training seed space")
    # Addition, odd multiplies and right xor shifts are all bijective modulo 2**62.
    x = (episode_id + seed * 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return (1 << 62) | (x ^ (x >> 31))


@dataclass
class AnchorEntry:
    policy_id: int
    generation: int
    policy: PolicyOnly
    file_sha256: str | None = None
    legacy_rule: bool = False


class LeaguePool:
    """SPEC Section 4.2 Opponent Pool: 70% all-current, 20% 1 frozen seat, 10% 2 frozen seats.

    The optional long league keeps milestones and a designated challenger outside the recent ring.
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
        self.seed = int(seed)
        self._rng = np.random.default_rng(seed)
        self._next_pid = 1
        self.initial_anchor: AnchorEntry | None = None
        self.recent_anchors: List[AnchorEntry] = []
        self.milestones: List[AnchorEntry] = []
        self.champions: List[AnchorEntry] = []
        self.champion_cursor = 0
        self.challenger: AnchorEntry | None = None
        self.milestone_interval = 0
        self.milestone_capacity = 0
        self._long_rng = np.random.default_rng([self.seed, 0x4C4F4E47])
        if self.max_recent_anchors < 1 or self.snapshot_interval < 1:
            raise ValueError("Invalid league capacity or interval")

    def _config(self) -> dict:
        return dict(seed=self.seed, deal_scheme=DEAL_SCHEME, snapshot_interval=self.snapshot_interval,
                    max_recent_anchors=self.max_recent_anchors, active_anchors_per_gen=self.active_anchors_per_gen)

    def _entries(self):
        entries = {}
        if self.initial_anchor:
            entries[self.initial_anchor.policy_id] = self.initial_anchor
        for a in [*self.recent_anchors, *self.milestones, *self.champions]:
            entries[a.policy_id] = a
        if self.challenger:
            entries[self.challenger.policy_id] = self.challenger
        return entries

    def describe(self) -> dict:
        return dict(
            interval=self.milestone_interval, capacity=self.milestone_capacity,
            initial_id=self.initial_anchor.policy_id if self.initial_anchor else None,
            recent_ids=[a.policy_id for a in self.recent_anchors],
            milestone_ids=[a.policy_id for a in self.milestones],
            challenger_id=self.challenger.policy_id if self.challenger else None,
            **(dict(champion_ids=[a.policy_id for a in self.champions], deal_offset=P5_OFFSET,
                    champion_cursor=self.champion_cursor) if self.champions else {}),
            versions={pid: dict(generation=a.generation, file_sha256=a.file_sha256,
                                legacy_rule=a.legacy_rule) for pid, a in self._entries().items()},
        )

    def state_dict(self) -> dict:
        return {
            "config": self._config(),
            "rng": self._rng.bit_generator.state,
            "long_rng": self._long_rng.bit_generator.state,
            "next_pid": self._next_pid,
            **self.describe(),
            "anchors": [(a.policy_id, a.generation, a.policy.state_dict()) for a in self._entries().values()],
        }

    def load_state_dict(self, state: dict, template: PolicyOnly) -> None:
        if state["config"] != self._config():
            raise ValueError(f"League configuration mismatch: {state['config']} vs {self._config()}")
        entries = {}
        for pid, generation, weights in state["anchors"]:
            if pid in entries or not 0 < pid < state["next_pid"] or generation < 0:
                raise ValueError("Invalid anchor identity")
            policy = copy.deepcopy(template).to(self.device).eval().requires_grad_(False)
            policy.load_state_dict(weights, strict=True)
            version = state.get("versions", {}).get(pid, {})
            if version.get("generation", generation) != generation:
                raise ValueError("Inconsistent anchor generation")
            entries[pid] = AnchorEntry(pid, generation, policy, version.get("file_sha256"),
                                       version.get("legacy_rule", False))
        initial = state.get("initial_id", next(iter(entries), None))
        recent, milestones = state["recent_ids"], state.get("milestone_ids", [])
        challenger = state.get("challenger_id")
        referenced = set(recent + milestones + [initial, challenger]) - {None}
        champs = state.get("champion_ids", [])
        if (set(champs) & referenced or len(set(champs)) != len(champs) or len(champs) > 4
                or state.get("deal_offset", 0) != (P5_OFFSET if champs else 0)
                or (champs and (not state.get("interval") or state.get("champion_cursor", -1) < 0))
                or any(i not in entries or not entries[i].file_sha256 for i in champs)):
            raise ValueError("Invalid champion pool")
        referenced.update(champs)
        self.champion_cursor = state.get("champion_cursor", 0)
        self.champions = [entries[i] for i in champs]
        if (referenced != set(entries) or len(set(recent)) != len(recent)
                or len(set(milestones)) != len(milestones)
                or len(recent) > self.max_recent_anchors or len(milestones) > state.get("capacity", 0)):
            raise ValueError("Invalid anchor references")
        self.milestone_interval = state.get("interval", 0)
        self.milestone_capacity = state.get("capacity", 0)
        if self.milestone_interval:
            self._validate_long(self.milestone_interval, self.milestone_capacity)
            self._long_rng.bit_generator.state = state["long_rng"]
        elif milestones or challenger:
            raise ValueError("Disabled long league contains historical opponents")
        self.initial_anchor = entries.get(initial)
        self.recent_anchors = [entries[pid] for pid in recent]
        self.milestones = [entries[pid] for pid in milestones]
        self.challenger = entries.get(challenger)
        self._next_pid = state["next_pid"]
        self._rng.bit_generator.state = state["rng"]

    def _validate_long(self, interval, capacity):
        if interval <= 0 or interval % self.snapshot_interval or capacity < 2:
            raise ValueError("Milestone interval must be a positive multiple of snapshot interval and capacity >= 2")

    def enable_long(self, interval: int = 2000, capacity: int = 8):
        """Explicit opt-in at a generation boundary, including after loading a v1.3 checkpoint."""
        self._validate_long(interval, capacity)
        if self.milestone_interval and (interval, capacity) != (self.milestone_interval, self.milestone_capacity):
            raise ValueError("Long league configuration mismatch on resume")
        self.milestone_interval = interval
        self.milestone_capacity = capacity
        for a in self.recent_anchors:
            if a.generation > 0 and a.generation % interval == 0:
                self._retain(a)

    def _retain(self, anchor):
        if any(a.generation == anchor.generation for a in self.milestones):
            return
        self.milestones.append(anchor)
        self.milestones.sort(key=lambda a: a.generation)
        if len(self.milestones) > self.milestone_capacity:
            # Preserve both ends of the timeline and prune the densest interior interval.
            versions = [a.generation for a in self.milestones]
            i = min(range(1, len(versions) - 1), key=lambda i: versions[i+1] - versions[i-1])
            self.milestones.pop(i)

    def _read_opponent(self, path, template, rule_id):
        data = Path(path).read_bytes()
        file_sha = sha256(data).hexdigest()
        raw = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
        if (raw.get("schema") != getattr(template, "schema", "ddz_policy_v1.2")
                or raw.get("farmer_cover", "off") != getattr(template, "cover", "off")
                or raw.get("encoder_hash") != encoder_hash()
                or raw.get("arch_cfg") != asdict(template.cfg) or raw.get("rule_id") != rule_id):
            raise ValueError(f"Incompatible frozen policy: {path}")
        legacy = "rule_spec" not in raw
        if not legacy and raw["rule_spec"] != asdict(load_rule_spec(rule_id)):
            raise ValueError(f"Frozen policy rule mismatch: {path}")
        generation = raw["generation"]
        policy = copy.deepcopy(template).to(self.device).eval().requires_grad_(False)
        policy.load_state_dict(raw["model"], strict=True)
        if not all(torch.isfinite(t).all() for t in raw["model"].values()):
            raise ValueError(f"Non-finite frozen policy: {path}")
        return AnchorEntry(self._next_pid, generation, policy, file_sha, legacy)

    def set_champions(self, files, template, rule_id, generation):
        """Pin verified champions separately from rotating snapshots."""
        if not self.milestone_interval or not 1 <= len(files) <= 4 or self.active_anchors_per_gen != 2:
            raise ValueError("Expected a long league with two active policies and 1-4 champions")
        pool = []
        for path, expected in files:
            a = self._read_opponent(path, template, rule_id)
            if (a.legacy_rule or a.file_sha256 != expected or not 0 <= a.generation <= generation
                    or any(b.file_sha256 == expected for b in pool)):
                raise ValueError("Invalid champion identity or generation")
            a.policy_id += len(pool)
            pool.append(a)
        if [a.file_sha256 for a in pool] != [a.file_sha256 for a in self.champions]:
            self._next_pid += len(pool)
            self.champions = pool

    def import_opponent(self, path, template, rule_id, current_generation, *, challenger=False):
        """Import a frozen deployment file. No optimizer, extra RNG draws or future policies."""
        if not self.milestone_interval:
            raise ValueError("Enable the long league before importing opponents")
        entry = self._read_opponent(path, template, rule_id)
        generation, file_sha = entry.generation, entry.file_sha256
        if not 0 <= generation < current_generation:
            raise ValueError(f"Expected a past generation in {path}")
        for a in self._entries().values():
            if a.generation != generation:
                continue
            if a.file_sha256 == file_sha and ((challenger and a == self.challenger)
                                             or (not challenger and a in self.milestones)):
                return a.policy_id
            raise ValueError(f"Generation {generation} already present in league")
        if not challenger and len(self.milestones) >= self.milestone_capacity:
            raise ValueError("Too many imported milestones for configured capacity")
        self._next_pid += 1
        if challenger:
            self.challenger = entry
        else:
            self._retain(entry)
        return entry.policy_id

    def add_anchor(self, policy: PolicyOnly, generation: int) -> int:
        pid = self._next_pid
        self._next_pid += 1
        pol = policy.to(self.device).eval().requires_grad_(False)
        entry = AnchorEntry(policy_id=pid, generation=generation, policy=pol)
        if self.initial_anchor is None:
            self.initial_anchor = entry
        self.recent_anchors.append(entry)
        if len(self.recent_anchors) > self.max_recent_anchors:
            self.recent_anchors.pop(0)
        if self.milestone_interval and generation > 0 and generation % self.milestone_interval == 0:
            self._retain(entry)
        return pid

    def build_policy_map(self, current_policy: PolicyOnly) -> Dict[int, PolicyOnly]:
        return {0: current_policy, **{pid: a.policy for pid, a in self._entries().items()}}

    def _active_pids(self):
        recent = [a.policy_id for a in self.recent_anchors]
        if self.champions:
            old = self.champions[self.champion_cursor % len(self.champions)]
            self.champion_cursor += 1
            peers = [a for a in self.recent_anchors if a.generation != old.generation]
            past = [a for a in self.milestones if a.generation != old.generation]
            if past and (not peers or self._long_rng.random() < .2):
                peers = past
            return [old.policy_id] + ([peers[self._long_rng.integers(len(peers))].policy_id] if peers else [])
        historical = [a.policy_id for a in self._entries().values()
                      if a.policy_id not in recent and a is not self.challenger and a.generation > 0]
        if not self.milestone_interval or not (historical or self.challenger):
            if len(recent) < 2:
                return []
            return self._rng.choice(recent, size=min(self.active_anchors_per_gen, len(recent)),
                                    replace=False).tolist()
        # Use the original stream for the same recent draw and seat masks. Only
        # the historical choice and forced cross-pairing consume the long stream.
        active = self._rng.choice(recent, size=min(self.active_anchors_per_gen, len(recent)),
                                  replace=False).tolist()
        if self.challenger and (not historical or self._long_rng.random() < .25):
            old = self.challenger.policy_id
        else:
            old = int(self._long_rng.choice(historical))
        if len(active) < self.active_anchors_per_gen:
            active.append(old)
        elif len(active) > 1 or self._long_rng.random() < .5:
            active[-1] = old
        return active

    def build_generation_plan(
        self,
        num_episodes: int,
        rule_id: str,
        next_episode_id: int,
    ) -> tuple[List[_ddz_cpp.EpisodeSpec], int]:
        """Choose seats before the deal. Keep the 70/20/10 mixture in both modes."""
        active_pids = self._active_pids()
        plan: List[_ddz_cpp.EpisodeSpec] = []
        ep_id = int(next_episode_id)
        for _ in range(num_episodes):
            seed = deal_seed(self.seed, ep_id + (P5_OFFSET if self.champions else 0))
            seat_pol = [0, 0, 0]
            if active_pids:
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
                        pid = int(self._rng.choice(active_pids))
                        if self.milestone_interval and len(active_pids) > 1 and pid in seat_pol:
                            pid = int(self._long_rng.choice([p for p in active_pids if p != pid]))
                        seat_pol[int(s)] = pid
            plan.append(_ddz_cpp.EpisodeSpec(ep_id, seed, rule_id, seat_pol))
            ep_id += 1
        return plan, ep_id

    def outcomes(self, episodes, behavior_generation: int):
        """Aggregate completed games, rotating physical seats to landlord, down, up.

        Scores are raw sums. Counts and wins permit exact aggregation across
        generations, including asymmetric doubles and heterogeneous farmers.
        """
        grouped = {}
        roles = {}
        frozen_counts = [0, 0, 0]
        active = set()
        heterogeneous = 0

        def record(key, score):
            stat = roles.setdefault(key, dict(count=0, wins=0, score_sum=0))
            stat["count"] += 1
            stat["wins"] += int(score > 0)
            stat["score_sum"] += score

        for ep in episodes:
            if ep["liveness_fault"] or ep["landlord"] not in (0, 1, 2):
                raise ValueError("Invalid episode for league diagnostics")
            l = ep["landlord"]
            seats = (l, (l + 1) % 3, (l + 2) % 3)
            team = tuple(ep["seat_policy"][s] for s in seats)
            rewards = [ep["reward"][s] for s in seats]
            if sum(rewards) or not all(rewards) or 0 not in team:
                raise ValueError("Invalid league outcome or lineup")
            active.update(team)
            n = 3 - team.count(0)
            frozen_counts[n] += 1
            heterogeneous += int(team[1] != team[2])
            group = grouped.setdefault(team, dict(pids=team, games=0, landlord_wins=0, score_sums=[0, 0, 0]))
            group["games"] += 1
            group["landlord_wins"] += int(rewards[0] > 0)
            for i, score in enumerate(rewards):
                group["score_sums"][i] += score
            if not n:
                continue
            if team[0] == 0:
                record("landlord", rewards[0])
            if team[1] == team[2] == 0:
                record("farmer_pair", rewards[1] + rewards[2])
            elif team[1] == 0:
                record("solo_farmer_down", rewards[1])
            elif team[2] == 0:
                record("solo_farmer_up", rewards[2])
        entries = self._entries()
        recent = {a.policy_id for a in self.recent_anchors}
        versions = {0: dict(generation=behavior_generation, source="current")}
        for pid in sorted(active - {0}):
            a = entries[pid]
            source = ("champion" if a in self.champions else "recent" if pid in recent else "challenger" if a is self.challenger
                      else "initial" if a is self.initial_anchor else "milestone")
            versions[pid] = dict(generation=a.generation, source=source)
        return dict(versions=versions, frozen_seat_counts=frozen_counts, mixed_farmers=heterogeneous,
                    current_vs_frozen=roles, lineups=list(grouped.values()))
