"""Optional P2 settings, public payout constraints and supervised play targets."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class TrainingPlan:
    # Absolute generation at the checkpoint immediately before the first update.
    start: int
    lr: float
    lr_final: float
    decay_gens: int
    kl_stop: float
    adv_clip: float
    mask_value: bool = False
    high_value_weight: float = 1.
    teacher_coef: float = 0.
    teacher_rows: int = 4096
    opening_weight: float = 1.
    partner_weight: float = 1.
    teacher_seed: int = 2026

    def __post_init__(self):
        for x in (self.start, self.decay_gens, self.teacher_seed, self.teacher_rows):
            if type(x) is not int or x < 0:
                raise ValueError("Training counters must be nonnegative integers")
        if not self.teacher_rows or type(self.mask_value) is not bool:
            raise ValueError("Invalid teacher budget or value mask")
        for x in (self.lr, self.lr_final, self.kl_stop, self.high_value_weight,
                  self.opening_weight, self.partner_weight):
            if not math.isfinite(x) or x <= 0:
                raise ValueError("Learning rates, KL threshold and weights must be positive and finite")
        if self.lr_final > self.lr or (self.lr_final != self.lr and self.decay_gens < 2):
            raise ValueError("Need lr_final <= lr and at least two updates for decay")
        if not self.adv_clip > 0 or not (0 <= self.teacher_coef < math.inf):
            raise ValueError("Invalid advantage clip or teacher coefficient")
        if not self.teacher_coef and (self.opening_weight != 1 or self.partner_weight != 1):
            raise ValueError("Focus weights require --teacher-coef > 0")

    def rate(self, generation: int) -> float:
        if generation <= self.start:
            raise ValueError("Generation precedes the training plan")
        if self.lr == self.lr_final or generation >= self.start + self.decay_gens:
            return self.lr_final
        progress = (generation - self.start - 1) / (self.decay_gens - 1)
        return self.lr_final + (self.lr - self.lr_final) * (1 + math.cos(math.pi * progress)) / 2


def allowed_scores(public: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """After doubles, each seat's absolute payoff is its current unit times 2**k.

    Current multiplier includes robs, bombs and rockets already played. No
    restrictions before PLAY, including zero on a cancelled deal.
    """
    d = 1 + public[:, 41:48:3].long()  # self, next, previous
    landlord = public[:, 15:18].long()
    other = torch.where(landlord[:, 0].bool(), d[:, 1] + d[:, 2], (d * landlord).sum(1))
    unit = (d[:, 0] * other).clamp_min(1) << public[:, 35:38].long().sum(1)
    points = support.abs().view(1, -1)
    multiple = points // unit[:, None]
    power_two = (multiple > 0) & ((multiple & (multiple - 1)) == 0)
    return (public[:, 3:4] == 0) | (power_two & (multiple * unit[:, None] == points))


def play_groups(public: np.ndarray, lengths: np.ndarray):
    """Indices are relative to the acting player, same as the public encoder."""
    playable = (public[:, 3] == 1) & (lengths > 1)
    opening = playable & (public[:, 15] == 1) & (public[:, 26] == 0)
    partner = playable & (((public[:, 16] == 1) & (public[:, 21] == 1)) |
                          ((public[:, 17] == 1) & (public[:, 20] == 1)))
    return playable, opening, partner


@dataclass
class TeacherTargets:
    picks: torch.Tensor
    weights: torch.Tensor
    counts: dict[str, int]


def teacher_targets(batch, teacher, plan: TrainingPlan, generation: int) -> TeacherTargets:
    """Label a uniform subset of on-policy, non-forced PLAY decisions.

    Only public actor arrays are copied to the teacher. Sparse weights have
    mean one over the entire generation, independent of the labeling budget.
    """
    offsets = batch.offsets.numpy()
    lengths = np.diff(offsets)
    eligible, opening, partner = play_groups(batch.public.numpy(), lengths)
    rows = np.flatnonzero(eligible)
    if len(rows) > plan.teacher_rows:
        rng = np.random.default_rng([plan.teacher_seed, generation, 0x504C4159])
        rows = np.sort(rng.choice(rows, plan.teacher_rows, replace=False))
    picks = np.zeros(len(lengths), dtype=np.int64)
    weights = np.zeros(len(lengths), dtype=np.float32)
    # Bound temporary feature arrays even for hands with thousands of actions.
    pos = 0
    while pos < len(rows):
        block = rows[pos:pos+2048]
        size = np.cumsum(lengths[block], dtype=np.int64)
        take = max(1, int(size.searchsorted(32768, side="right")))
        block = block[:take]
        pos += take
        off = np.r_[0, size[:take]]
        rec = np.arange(off[-1]) + np.repeat(offsets[block] - off[:-1], lengths[block])
        visible = {k: getattr(batch, k).numpy()[block] for k in ("cards", "public", "hist", "mask")}
        visible.update(legal_rec=batch.legal_rec.numpy()[rec], offsets=off)
        labels = np.asarray(teacher.choose(visible))
        if (labels.shape != block.shape or labels.dtype.kind not in "iu"
                or (labels < 0).any() or (labels >= lengths[block]).any()):
            raise ValueError("Invalid teacher action")
        picks[block] = labels
    if len(rows):
        weights[rows] = np.where(opening[rows], plan.opening_weight,
                                 np.where(partner[rows], plan.partner_weight, 1.))
        weights *= len(weights) / weights.sum(dtype=np.float64)
    counts = dict(eligible=int(eligible.sum()), labeled=len(rows),
                  opening=int(opening[rows].sum()), partner=int(partner[rows].sum()))
    return TeacherTargets(torch.from_numpy(picks), torch.from_numpy(weights), counts)
