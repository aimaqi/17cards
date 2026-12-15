from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch

from ddz.bots import BaseBot
from ddz.env.env import Env
from ddz.nn.export import PolicyOnly
from ddz.obs.encoder import Encoder
from ddz.train.faults import LivenessFault


@dataclass
class PairedEvalResult:
    rule_id: str
    num_seeds: int
    mean_diff: float
    ci_low: float
    ci_high: float
    win_rate_a: float
    landlord_rate_a: float
    mean_abs_score: float


class _GreedyPolicyWrapper(BaseBot):
    def __init__(self, policy: PolicyOnly, device: torch.device) -> None:
        self.policy = policy
        self.device = device
        self.full_history = policy.cfg.uses_gru
        self.enc = Encoder()
        self.use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    @torch.inference_mode()
    def act(self, view, legal):
        if len(legal) == 1:
            return legal[0]
        obs = self.enc.actor([view], full_history=self.full_history)
        csr = self.enc.actions([legal])
        obs_d = type(obs)(
            cards=obs.cards.to(self.device),
            public=obs.public.to(self.device),
            hist=obs.hist.to(self.device),
            mask=obs.mask.to(self.device),
        )
        csr_d = type(csr)(rec=csr.rec.to(self.device), offsets=csr.offsets.to(self.device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logits, _ = self.policy(obs_d, csr_d)
        return legal[int(torch.argmax(logits).item())]


def _play_one_match(
    env: Env,
    seed: int,
    rule_id: str,
    seat_bots: Tuple[BaseBot, BaseBot, BaseBot],
) -> Tuple[Tuple[int, int, int], int]:
    env.reset(seed, rule_id)
    picks = []
    while True:
        pend = env.pending()
        if not pend:
            raise RuntimeError("Evaluation match ended without terminal reward")
        choices = {}
        for s in pend:
            legal = env.legal(s)
            choices[s] = seat_bots[s].act(env.observe(s), legal)
            picks.append(legal.index(choices[s]))
        res = env.step(choices)
        if res.liveness_fault:
            raise LivenessFault([dict(
                seed=seed, rule_id=rule_id, picks=picks, liveness_fault=True,
                reward=res.reward.tolist(), landlord=env.landlord, redeals=env.redeal_count,
                seat_policy=[type(b).__name__ for b in seat_bots],
            )])
        if res.done:
            return tuple(int(x) for x in res.reward.tolist()), env.landlord


def evaluate_paired_vs_bot(
    policy_a: PolicyOnly,
    opponent: BaseBot,
    device: torch.device,
    rule_id: str = "classic_rob_v1",
    num_seeds: int = 40,
    seed_offset: int = 900_000_000,
) -> PairedEvalResult:
    """SPEC Section 7.2/7.3 exact paired duplicate evaluation with cluster bootstrap 95% CI."""
    bot_a = _GreedyPolicyWrapper(policy_a, device)
    env = Env()
    diffs = np.zeros(num_seeds, dtype=np.float64)
    wins_a = 0
    total_focal = 0
    landlord_a = 0
    abs_scores = []

    for i in range(num_seeds):
        seed = seed_offset + i * 97 + 13
        if rule_id == "dz_fixed_v1":
            # 2-table paired: A landlord vs B peasants, then B landlord vs A peasants
            # Find which seat is landlord for this seed
            env.reset(seed, rule_id)
            L = env.landlord
            seats_1 = tuple(bot_a if s == L else opponent for s in range(3))
            seats_2 = tuple(opponent if s == L else bot_a for s in range(3))
            r1, _ = _play_one_match(env, seed, rule_id, seats_1)
            r2, _ = _play_one_match(env, seed, rule_id, seats_2)
            # D_d = [L_d(A;B,B) - L_d(B;A,A)] / 2
            diffs[i] = 0.5 * (r1[L] - r2[L])
            wins_a += int(r1[L] > 0) + int(r2[L] < 0)
            total_focal += 2
            landlord_a += 1
            abs_scores.extend([abs(r1[L]), abs(r2[L])])
        else:
            # 6-table focal-seat paired protocol (SPEC Section 7.3)
            # For j in 0,1,2: table1 focal=A others=B; table2 focal=B others=A
            seed_sum = 0.0
            for j in range(3):
                seats_1 = tuple(bot_a if s == j else opponent for s in range(3))
                seats_2 = tuple(opponent if s == j else bot_a for s in range(3))
                r1, L1 = _play_one_match(env, seed, rule_id, seats_1)
                r2, _ = _play_one_match(env, seed, rule_id, seats_2)
                seed_sum += float(r1[j] - r2[j])
                wins_a += int(r1[j] > 0)
                total_focal += 1
                if L1 == j:
                    landlord_a += 1
                abs_scores.extend([abs(r1[j]), abs(r2[j])])
            diffs[i] = seed_sum / 6.0

    # Seed-cluster bootstrap (2,000 resamples for fast online tracking)
    rng = np.random.default_rng(12345)
    boot_idx = rng.integers(0, num_seeds, size=(2000, num_seeds))
    boot_means = diffs[boot_idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return PairedEvalResult(
        rule_id=rule_id,
        num_seeds=num_seeds,
        mean_diff=float(diffs.mean()),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        win_rate_a=float(wins_a) / max(1, total_focal),
        landlord_rate_a=float(landlord_a) / max(1, total_focal),
        mean_abs_score=float(np.mean(abs_scores)) if abs_scores else 0.0,
    )
