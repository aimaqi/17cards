"""Dispatch the tested landlord closing profiles without changing farmer play."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from ddz.nn import rocket_timing
from ddz.nn.rocket_timing import can_wait

__all__ = ['can_wait', 'closing_moves', 'implementation_digest']


def implementation_digest(mode):
    if mode != 6:
        return rocket_timing.implementation_digest(mode)
    parent = bytes.fromhex(rocket_timing.implementation_digest(5))
    return sha256(parent + Path(__file__).read_bytes()).hexdigest()


def intervene(cards, public):
    """Preserve early discretion when a farmer bomb can still add a doubling.

    The extension remains available after any certified move: the farmers'
    sizes and unseen set can only shrink, while a quad moves intact from
    hand to played cards. A forced spring never gives a farmer a turn to
    break it. This avoids starting a line that will lose its continuation.
    """
    landlord = (public[:, 3] & public[:, 15]).astype(bool)
    rocket = cards[:, 0, 13:].all(1) | ((public[:, 37] > 0) & cards[:, 1, 13:].all(1))
    short = public[:, 24:26].min(1) <= 4
    quad = (cards[:, :2, :13] == 4).any((1, 2))
    outside = (cards[:, 6, :13] == 4).any(1)
    spring = ~public[:, 27:29].any(1)
    return landlord & rocket & (short | quad | ~outside | spring)


def closing_moves(cards, public, rec, offsets, *, recapture=False, landlord_chain=0):
    if landlord_chain != 6:
        return rocket_timing.closing_moves(cards, public, rec, offsets, recapture=recapture,
                                          landlord_chain=landlord_chain)
    mask = rocket_timing.closing_moves(cards, public, rec, offsets, recapture=recapture,
                                       landlord_chain=2)
    rows = np.flatnonzero(intervene(cards, public) & (np.diff(offsets) > 1))
    if len(rows):
        sizes = np.diff(offsets)[rows]
        sub = np.r_[0, sizes.cumsum()]
        idx = np.arange(sub[-1]) + np.repeat(offsets[rows]-sub[:-1], sizes)
        mask[idx] = rocket_timing.closing_moves(cards[rows], public[rows], rec[idx], sub,
                                                recapture=recapture, landlord_chain=5)
    return mask
