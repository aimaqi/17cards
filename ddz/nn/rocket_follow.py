"""Check the next lead after spending a rocket, including a second contested trick."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from ddz import _ddz_cpp
from ddz.nn import rocket


def implementation_digest(mode):
    if mode == 3:
        return rocket.implementation_digest()
    if mode == 4:
        return sha256(bytes.fromhex(rocket.implementation_digest()) + Path(__file__).read_bytes()).hexdigest()
    return None


def after_rocket(cards, public, first=None, down=None, up=None):
    """Project a new free lead using just cards confirmed played on this line."""
    c, p = cards.copy(), public.copy()
    if first is not None:
        for seat, rank in enumerate((first, down, up)):
            if rank is None:
                continue
            c[6 if seat else 0, rank] -= 4
            c[1+seat, rank] += 4
            p[23+seat] -= 4
            p[26+seat] += 1
            p[36] += 1
    c[0, 13:] = 0
    c[1, 13:] = 1
    c[5] = 0
    p[19:23] = [0, 0, 0, 1]
    p[29:32] = [1, 0, 0]
    p[23] -= 2
    p[26] += 1
    p[37] += 1
    if not p[23]:
        return True
    legal = _ddz_cpp.generate_legal_play_moves(c[0], bytes(19), True, 'classic_rob_v1')
    if len(legal) == 1:
        return legal[0, 18] == p[23]
    # After spending the rocket this is exactly the existing closing policy.
    return bool(rocket.closing_moves(c[None], p[None], legal, np.array([0, len(legal)]),
                                     recapture=True, landlord_chain=3).any())


def offer(cards, pub, rank):
    """Prove all distinct replies to a quad. A counter may end the game immediately."""
    higher = [int(r) for r in np.flatnonzero(cards[6, :13] == 4) if r > rank]
    down, up = pub[24:26]
    if not higher or max(down, up) < 4 or 4 in (down, up):
        return False
    if not after_rocket(cards, pub, rank):
        return False
    for r in higher:
        if up > 4 and not after_rocket(cards, pub, rank, None, r):
            return False
        if down > 4:
            if not after_rocket(cards, pub, rank, r):
                return False
            if up > 4 and any(not after_rocket(cards, pub, rank, r, s) for s in higher if s > r):
                return False
    return True


def closing_moves(cards, public, rec, offsets, *, recapture=False, landlord_chain=0):
    mode = 3 if landlord_chain == 4 else landlord_chain
    mask = rocket.closing_moves(cards, public, rec, offsets, recapture=recapture, landlord_chain=mode)
    if landlord_chain != 4:
        return mask
    p = public
    active = (p[:, 3] & p[:, 15] & p[:, 38]).astype(bool) & p[:, 4:7].any(1)
    active &= cards[:, 0, 13:].all(1) & p[:, 24:26].all(1) & (np.diff(offsets) > 1)
    active &= p[:, 27:29].any(1) & (p[:, 23] <= 18)
    for i in np.flatnonzero(active):
        lo, hi = offsets[i:i+2]
        moves, safe = rec[lo:hi], mask[lo:hi]
        rockets = np.flatnonzero(moves[:, 15] == 14)
        if not len(rockets):
            continue
        # A larger proof budget cannot justify discarding an earlier win.
        # Reorder an existing line only if a quad can invite another doubling.
        bombs = np.flatnonzero(moves[:, 15] == 13)
        for k in sorted(bombs, key=lambda j: moves[j, 16]):
            if offer(cards[i], p[i], int(moves[k, 16])):
                safe[:] = 0
                safe[k] = 1
                break
        # The rocket always wins its trick. The next hand can be a contested
        # lead if the ordinary solver proves a second recapture. After an
        # offer the hand is at most 14, so this check is available again.
        if not safe.any() and p[i, 23] <= 14 and after_rocket(cards[i], p[i]):
            safe[rockets[0]] = 1
    return mask
