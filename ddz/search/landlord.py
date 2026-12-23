"""Public-hand planning for landlord root recall. Only rollouts score the plans."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ddz import _ddz_cpp
from ddz.env.types import Action, ActionKind, PolicyView

BOMBS = (ActionKind.BOMB, ActionKind.ROCKET)


def phase_name(view: PolicyView) -> str:
    if not view.public[22]:
        return 'response'
    return 'opening' if not view.public[26] else 'lead'


def high_stakes(view: PolicyView) -> bool:
    # Same public base multiplier as P4-2. Seat doubles enter terminal scores.
    return bool(view.public[35:38].sum() >= 2)


def remaining_turns(hand: np.ndarray, rule_id: str) -> int:
    """Feasible lead plan: one compound play, then one play per remaining rank.

    An upper bound ignoring interruptions. Generate the next lead from the actual
    remainder, so attachments, chains, rocket and repeated wings obey the engine.
    """
    if not hand.any():
        return 0
    leads = _ddz_cpp.generate_legal_play_moves(hand, bytes(19), True, rule_id)
    return 1 + int(np.count_nonzero(leads[:, :15] != hand, axis=1).min())


def plan_indices(view: PolicyView, legal: Sequence[Action], order: Sequence[int],
                 width: int, *, partition=False) -> list[int]:
    """Recall bombs, prior favorites, control options and distinct hand layouts."""
    if len(order) <= width:
        return list(order)
    hand = view.cards[0]
    unseen = view.cards[6]
    picks = [i for i in order if legal[i].kind in BOMBS]
    picks.extend(order[:4])
    ordinary = [i for i in order if legal[i].n and legal[i].kind not in BOMBS]
    if not ordinary:
        return picks
    if not view.public[22]:
        # The same type and length as the table. Compare cheapest cover and
        # strongest response alongside passing and every available bomb.
        picks.extend((min(ordinary, key=lambda i: legal[i].main),
                      max(ordinary, key=lambda i: legal[i].main)))

    # Highest possible same-type opposition, using the union of the two hands.
    # The reserve is only a recall preference. Bombs can still overtake it.
    ranks = np.arange(15)
    tops = [np.max(ranks[unseen >= n], initial=-1) for n in (1, 2, 3)]
    turns = opening_turns(legal, hand) if partition else None
    costs, layouts = {}, {}
    for i in ordinary:
        move = legal[i]
        left = hand - move.to_numpy()[:15]
        splits = (left > 0) & (left < hand)
        intact = int((left == 4).sum()) + int(left[13] and left[14])
        reserve = sum(int(((left >= n) & (ranks > top)).sum())
                      for n, top in enumerate(tops, 1))
        future = turns[i] if turns is not None else remaining_turns(left, view.rule_id)
        costs[i] = (future, -intact, -reserve,
                    int(splits.sum()), -move.n)
        layouts[i] = (move.kind, move.run, tuple(hand[splits]), intact)
    # Stable ties inherit the policy order. Reserve one slot per shape before
    # comparing different ways to split the same shape (including attachments).
    ranked = sorted(ordinary, key=costs.get)
    if partition:
        # Include the shortest layout and the best intact-bomb alternative
        # even when both open with the same shape.
        picks.extend((ranked[0], min(ranked, key=lambda i: (costs[i][1], costs[i][0]))))
    for groups in (lambda i: legal[i].kind, layouts.get):
        seen = set()
        for i in ranked:
            group = groups(i)
            if group not in seen:
                seen.add(group)
                picks.append(i)
    return picks


def robust_gain(scores: np.ndarray) -> bool:
    """A proposed switch must still gain points without its best single deal."""
    diff = scores[:, 1].astype(np.float64) - scores[:, 0]
    return bool(diff.sum() - diff.max() > 0)


def downside_penalty(scores: np.ndarray) -> float:
    """Charge half the deterioration in the worst decile of terminal payouts.

    Each move has its own tail. Improving the tail cannot by itself justify
    sacrificing expected points, so the penalty is always nonnegative.
    """
    count = (len(scores) + 9) // 10
    low = np.partition(scores, count - 1, axis=0)[:count].mean(axis=0)
    return 0.5 * max(0., float(low[0] - low[1]))


def initiative_penalty(scores: np.ndarray, kept: np.ndarray) -> float:
    """Compare expected losses on leads taken over by the farmers.

    A successful hand-off costs nothing. Only penalize additional downside in
    worlds where the farmers actually play over the landlord's lead.
    """
    losses = np.where(kept, 0., np.maximum(-scores.astype(float), 0.)).mean(0)
    return .5 * max(0., float(losses[1] - losses[0]))


def opening_turns(legal: Sequence[Action], hand: np.ndarray, budget=120_000):
    """Bounded hand partition using only engine-approved subsets of the full lead.

    At each step cover one remaining rank. Any complete layout must contain
    such a play, so permutations of the same layout need not be expanded.
    Counts fit in three bits; the high bit of each nibble guards subtraction.
    If capped, remaining independent ranks give a feasible upper bound.
    """
    def pack(counts):
        return sum(int(n) << (4*r) for r, n in enumerate(counts))

    guard = sum(8 << (4*r) for r in range(15))
    full = pack(hand)
    codes = [pack(a.counts) for a in legal]
    by_rank = [[] for _ in range(15)]
    for i in sorted(range(len(legal)), key=lambda j: (-legal[j].n, legal[j].key)):
        for r, n in enumerate(legal[i].counts):
            if n:
                by_rank[r].append(codes[i])
    ranks = sorted(range(15), key=lambda r: len(by_rank[r]))
    memo = dict.fromkeys(codes, 1)
    memo[0] = 0

    def solve(state):
        nonlocal budget
        if state in memo:
            return memo[state]
        left = [r for r in ranks if (state >> (4*r)) & 7]
        best = len(left)
        for code in by_rank[left[0]]:
            if budget <= 0 or best <= 2:
                break
            budget -= 1
            if ((state | guard) - code) & guard == guard:
                best = min(best, 1 + solve(state-code))
        memo[state] = best
        return best

    return [solve(full-code) for code in codes]
