from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Dict, List, Sequence, Tuple

import torch

from ddz.env.env import Env
from ddz.env.types import Action, Deal, PolicyView, PrivateLabel, Seat


@dataclass(frozen=True)
class StepRecord:
    """One atomic environment transition (1 seat normally, 3 seats in DOUBLE)."""

    choices: Tuple[Tuple[Seat, Action], ...]
    pick_indices: Tuple[Tuple[Seat, int], ...]
    legal_digests: Tuple[Tuple[Seat, str], ...]
    behavior_logp: Tuple[Tuple[Seat, float], ...]
    redeal_idx: int


@dataclass
class EpisodeLog:
    episode_id: int
    seed: int
    rule_id: str
    deal: Deal | None = None
    version: int = 0
    steps: List[StepRecord] = field(default_factory=list)
    final_reward: Tuple[int, int, int] = (0, 0, 0)
    liveness_fault: bool = False


@dataclass
class ReplayedRow:
    view: PolicyView
    private: PrivateLabel
    legal: Tuple[Action, ...]
    seat: Seat
    pick: int
    old_logp: float
    target: int
    redeal_idx: int
    episode_id: int


def legal_digest(actions: Sequence[Action]) -> str:
    h = hashlib.blake2b(digest_size=8)
    for a in actions:
        h.update(a.raw)
    return h.hexdigest()


def replay_episode(
    log: EpisodeLog,
    full_history: bool = True,
    hist_cap: int = 16,
    redeal_target: str = "zero_bootstrap",
) -> List[ReplayedRow]:
    """Deterministically replay an EpisodeLog and rebuild obs/private/targets.

    Enforces SPEC v1.2 invariants:
    - Exact pending seat set, legal action digest, and pick index parity.
    - Supports `redeal_target='zero_bootstrap'` (redeal discarded rows get 0)
      or `redeal_target='match_return'` (all rows get final match reward).
    """
    env = Env()
    env.reset(log.seed, log.rule_id, deal=log.deal)

    rows_by_deal: List[List[ReplayedRow]] = [[]]
    final_res_reward: Tuple[int, int, int] | None = None

    for step_idx, rec in enumerate(log.steps):
        pend = env.pending()
        choice_map: Dict[Seat, Action] = dict(rec.choices)
        pick_map: Dict[Seat, int] = dict(rec.pick_indices)
        digest_map: Dict[Seat, str] = dict(rec.legal_digests)
        logp_map: Dict[Seat, float] = dict(rec.behavior_logp)

        if set(choice_map.keys()) != set(pend):
            raise ValueError(
                f"Replay mismatch at episode {log.episode_id} step {step_idx}: "
                f"pending={pend}, logged={tuple(choice_map.keys())}"
            )

        for seat in pend:
            leg = env.legal(seat)
            dig = legal_digest(leg)
            if dig != digest_map[seat]:
                raise ValueError(
                    f"Legal set digest mismatch at episode {log.episode_id} step {step_idx} seat {seat}"
                )
            pick = pick_map[seat]
            if not (0 <= pick < len(leg)) or leg[pick] != choice_map[seat]:
                raise ValueError(
                    f"Action index mismatch at episode {log.episode_id} step {step_idx} seat {seat}"
                )
            view = env.observe(seat, full_history=full_history, hist_cap=hist_cap)
            priv = env.training_state(seat)
            rows_by_deal[-1].append(
                ReplayedRow(
                    view=view,
                    private=priv,
                    legal=leg,
                    seat=seat,
                    pick=pick,
                    old_logp=float(logp_map[seat]),
                    target=0,
                    redeal_idx=env.redeal_count,
                    episode_id=log.episode_id,
                )
            )

        res = env.step(choice_map)
        if res.liveness_fault:
            if not log.liveness_fault:
                raise ValueError(f"Unexpected liveness_fault during replay of episode {log.episode_id}")
            break
        if res.redealt:
            rows_by_deal.append([])
        if res.done:
            final_res_reward = tuple(int(x) for x in res.reward.tolist())

    if not log.liveness_fault:
        if final_res_reward is None:
            raise ValueError(f"Episode {log.episode_id} replay did not reach terminal state")
        if final_res_reward != log.final_reward:
            raise ValueError(
                f"Reward mismatch at episode {log.episode_id}: "
                f"replayed={final_res_reward}, logged={log.final_reward}"
            )

    # Assign training return targets according to redeal_target policy
    all_rows: List[ReplayedRow] = []
    num_deals = len(rows_by_deal)
    for d_idx, deal_rows in enumerate(rows_by_deal):
        is_final_deal = d_idx == (num_deals - 1)
        for r in deal_rows:
            if is_final_deal and final_res_reward is not None:
                r.target = final_res_reward[r.seat]
            elif redeal_target == "zero_bootstrap":
                r.target = 0
            elif redeal_target == "match_return" and final_res_reward is not None:
                r.target = final_res_reward[r.seat]
            else:
                raise ValueError(f"Invalid redeal_target: {redeal_target}")
            all_rows.append(r)

    return all_rows
