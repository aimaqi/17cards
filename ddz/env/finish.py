"""Conservative public-information finish guard for the two no-wildcard scoring rules."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ddz.env.types import Action, ActionKind, Phase, PolicyView


def provably_maximal(cards, finish: Action) -> bool:
    """Sufficient condition for a legal finish to maximize the acting player's raw score.

    Rob and double decisions are final. A winning side cannot acquire a new spring
    by waiting: farmers' non-pass counts cannot decrease, and a farmer can only
    act after the landlord has already led. Check each possible source of future
    bombs conservatively, treating both other hands as one unknown union.
    """
    def potential(hand):
        return 4 in hand[:13] or bool(hand[13] and hand[14])

    if not finish.n or finish.counts != tuple(cards[0]):
        raise ValueError("Expected a legal move playing the entire hand")
    return not potential(cards[6]) and (
        finish.kind in (ActionKind.BOMB, ActionKind.ROCKET) or not potential(cards[0]))


def best_finish(view: PolicyView, legal: Sequence[Action]) -> Action | None:
    if view.phase != Phase.PLAY or view.rule_id not in ("classic_rob_v1", "dz_fixed_v1"):
        return None
    n = int(view.public[23])
    for action in legal:
        if action.n == n and provably_maximal(view.cards, action):
            return action
    return None


def guard_picks(batch, picks):
    """Apply the same test in-place to a batch of local action indices."""
    starts = batch["offsets"][:-1]
    rec = batch["legal_rec"]
    sizes = batch["public"][:, 23]
    active = ((batch["public"][:, 3] == 1) & (rec[starts + picks, 18] != sizes)
              & (np.maximum.reduceat(rec[:, 18], starts) == sizes))
    for i in np.flatnonzero(active):
        lo, hi = batch["offsets"][i:i+2]
        for j in np.flatnonzero(rec[lo:hi, 18] == sizes[i]):
            if provably_maximal(batch["cards"][i], Action.from_array(rec[lo+j])):
                picks[i] = j
                break
