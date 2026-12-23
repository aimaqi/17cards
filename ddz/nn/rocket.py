"""Public-information landlord finishes with a reserved rocket."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from ddz import _ddz_search_cpp


def implementation_digest():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def exposure(public):
    """Landlord points at stake before further bombs or a spring."""
    doubles = public[:, 41:48:3].astype(np.int64) + 1
    return (doubles[:, 0] * doubles[:, 1:].sum(1)) << public[:, 35:38].sum(1, dtype=np.int64)


def _forced(cards, pub, rec, offsets, rows):
    sizes = np.diff(offsets)[rows]
    sub = np.r_[0, sizes.cumsum()]
    indices = np.arange(sub[-1]) + np.repeat(offsets[rows]-sub[:-1], sizes)
    ok = _ddz_search_cpp.closing_moves(cards[rows], pub[rows], rec[indices], sub,
                                        allow_lower_bombs=True)
    return indices, ok


def _after_rocket(cards, public, rec, rows, moves, rockets):
    """Certify the next rocket and every subsequent landlord lead.

    Simulate a live trick with PASS and the rocket as options. Keep ALL unseen
    cards and both original sizes. Removing any farmer plays can only weaken
    their covers. After two passes the rocket can be led instead.
    """
    hand, pub = cards[rows], public[rows]
    hand[:, 0] -= rec[moves, :15]
    pub[:, 23] -= rec[moves, 18]
    replies = np.zeros((len(rows)*2, rec.shape[1]), dtype=rec.dtype)
    replies[1::2] = rec[rockets]
    off = np.arange(len(rows)+1, dtype=np.int64)*2
    return _ddz_search_cpp.closing_moves(hand, pub, replies, off, allow_lower_bombs=True)[1::2]


def extend(cards, pub, rec, offsets, mask):
    """Add guaranteed options only on landlord turns with an owned or spent rocket."""
    held = cards[:, 0, 13:].all(1)
    spent = (pub[:, 37] > 0) & cards[:, 1, 13:].all(1)
    outside = (cards[:, 6, :13] == 4).any(1) & (pub[:, 24:26].max(1) >= 4)
    active = (pub[:, 3] & pub[:, 15] & pub[:, 38]).astype(bool)
    active &= pub[:, 4:7].any(1) & pub[:, 24:26].all(1) & (np.diff(offsets) > 1)
    active &= (held | spent) & outside
    rows = np.flatnonzero(active)
    if not len(rows):
        return mask

    # Re-enter the same forced finish after a counter, including after the
    # rocket has been spent and outside quads might still exist.
    indices, ok = _forced(cards, pub, rec, offsets, rows)
    mask[indices] |= ok
    stakes = exposure(pub)
    trials = []
    for i in rows[held[rows] & pub[rows, 27:29].any(1)]:
        lo, hi = offsets[i:i+2]
        actions = rec[lo:hi]
        rockets = np.flatnonzero(actions[:, 15] == 14)
        if not len(rockets):
            continue
        quads = np.flatnonzero(cards[i, 0, :13] == 4)
        highest = np.flatnonzero(cards[i, 6, :13] == 4)[-1]
        sizes = pub[i, 24:26]
        kind, rank, length = actions[:, 15], actions[:, 16], actions[:, 18]
        bomb = kind == 13
        # Neither farmer may finish in the intervening trick, even by
        # overtaking a partner. They can play the same length or a quad.
        playable = (kind > 0) & (kind < 14) & ~actions[:, 13:15].any(1)
        playable &= bomb | (~actions[:, quads].any(1) & (length != sizes[0]) & (length != sizes[1]))
        if 4 in sizes:
            playable &= bomb & (rank >= highest)
        # Spend more work on high stakes. Try the weakest legal bait first,
        # then longer plays. Never relax the proof to meet the work budget.
        attempts = np.flatnonzero(playable)
        if len(attempts):
            key = np.where(bomb, rank.astype(int), 40-length.astype(int))
            limit = 32 if stakes[i] >= 8 else 12
            for j in attempts[np.argsort(key[attempts], kind='stable')[:limit]]:
                trials.append((i, lo+j, lo+rockets[0], bomb[j] and rank[j] < highest))
    if trials:
        parents, moves, rockets, bait = np.array(trials, dtype=np.int64).T
        won = _after_rocket(cards, pub, rec, parents, moves, rockets).astype(bool)
        mask[moves[won]] = 1
        # Same guaranteed payoff including every intact bomb. Offer a cover
        # for an extra doubling only when we can win against both passes too.
        for k in np.flatnonzero(won & bait.astype(bool))[::-1]:
            i = parents[k]
            mask[offsets[i]:offsets[i+1]] = 0
            mask[moves[k]] = 1
    return mask


def closing_moves(cards, public, rec, offsets, *, recapture=False, landlord_chain=0):
    engine = 2 if landlord_chain == 3 else landlord_chain
    mask = _ddz_search_cpp.closing_moves(cards, public, rec, offsets, recapture=recapture,
                                        landlord_chain=engine)
    if landlord_chain == 3:
        return extend(cards, public, rec, offsets, mask)
    return mask
