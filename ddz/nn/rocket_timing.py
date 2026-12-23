"""Landlord rocket timing, including a certified pass on expensive tricks."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from ddz import _ddz_cpp
from ddz.nn import rocket, rocket_follow


def implementation_digest(mode):
    if mode != 5:
        return rocket_follow.implementation_digest(mode)
    parent = bytes.fromhex(rocket_follow.implementation_digest(4))
    return sha256(parent + Path(__file__).read_bytes()).hexdigest()


def can_wait(cards, p):
    """May both farmers act once before the landlord spends the rocket?

    If down led, up already passed. Passing lets down lead and up respond.
    If up led, down can only cover the live trick or pass. In the latter
    case up leads freely before we next act. All possible covers have the
    same length as the table or are quads, as we hold the only rocket.
    """
    if (not p[3] or not p[15] or p[22] or not p[27:29].any()
            or not cards[0, 13:].all() or not (cards[6, :13] == 4).any()):
        return False
    table = cards[5]
    if not ((table[:13] == 4).any() or (table[12] and table[12] == table.sum())):
        return False
    # No change to the payout floor: rocket followed by one intact final
    # combination still wins regardless of what is played while we wait.
    rest = cards[0].copy()
    rest[13:] = 0
    if rest.any():
        if (rest == 4).any():
            return False
        leads = _ddz_cpp.generate_legal_play_moves(rest, bytes(19), True, 'classic_rob_v1')
        if not (leads[:, 18] == rest.sum()).any():
            return False
    down, up = p[24:26]
    unseen = _ddz_cpp.generate_legal_play_moves(cards[6], bytes(19), True, 'classic_rob_v1')
    lengths = unseen[:, 18]
    if up in lengths:
        return False
    if p[20] and p[30]:
        return down not in lengths
    return bool(p[21] and p[29] and down != 4 and down != table.sum())


def closing_moves(cards, public, rec, offsets, *, recapture=False, landlord_chain=0):
    mode = 4 if landlord_chain == 5 else landlord_chain
    mask = rocket_follow.closing_moves(cards, public, rec, offsets, recapture=recapture, landlord_chain=mode)
    if landlord_chain != 5:
        return mask
    p = public
    active = (p[:, 3] & p[:, 15] & p[:, 38]).astype(bool) & p[:, 4:7].any(1)
    active &= cards[:, 0, 13:].all(1) & p[:, 24:26].all(1) & (np.diff(offsets) > 1)
    active &= p[:, 27:29].any(1) & (cards[:, 6, :13] == 4).any(1)
    stakes = rocket.exposure(p)
    for i in np.flatnonzero(active):
        lo, hi = offsets[i:i+2]
        moves, safe = rec[lo:hi], mask[lo:hi]
        if (stakes[i] >= 8 and moves[0, 15] == 0 and safe[moves[:, 15] == 14].any()
                and can_wait(cards[i], p[i])):
            safe[0] = 1
        # A farmer reporting one card cannot go out on an unbeatable single.
        # It can still draw a quad from the other seat. Keep the original
        # play eligible if even an overbomb leaves a certified rocket close.
        if (1 not in p[i, 24:26] or 4 in p[i, 24:26] or (cards[i, 0, :13] == 4).any()):
            continue
        highest = np.flatnonzero(cards[i, 6])[-1]
        singles = np.flatnonzero((moves[:, 15] == 1) & (moves[:, 16] > highest) & (moves[:, 16] < 13))
        rockets = np.flatnonzero(moves[:, 15] == 14)
        if len(singles) and len(rockets):
            rows = np.full(len(singles), i)
            wins = rocket._after_rocket(cards, p, rec, rows, lo+singles, np.full(len(rows), lo+rockets[0]))
            safe[singles] |= wins
    return mask
