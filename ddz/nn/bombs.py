"""Compare midgame passes and bombs against the incumbent's actual response."""
from __future__ import annotations

import torch

from ddz.nn.cooperation import PairNet, ranked, rerank
from ddz.nn.evidence import recent_plays
from ddz.nn.farmers import last_two


GROUPS = ('hold', 'take', 'change_bomb')


def specialist(dim):
    # At most five bombs (including a possible rocket) in a 20-card hand.
    return PairNet(dim, landlord=True, width=6, plans=True, conditional=True,
                   evidence=True, control=True, pressure=True)


def groups(old, new):
    return torch.where(new == 0, 0, torch.where(old == 0, 1, 2))


def alternatives(pub, rec, owner, scores, solved):
    """Flat root and move indices. Retain ordinary covers, openings and solved plays."""
    best = ranked(scores, owner, len(pub), 2)
    first = best[:, 0]
    kind = rec[:, 15]
    option = (kind == 0) | (kind == 13) | (kind == 14)
    largest = torch.zeros_like(pub[:, 23]).scatter_reduce_(0, owner, rec[:, 18], reduce='amax')
    active = (pub[:, 3].bool() & pub[:, 15].bool() & ~pub[:, 22].bool() & (pub[:, 26] > 0)
              & ((pub[:, 23] > 10) | (pub[:, 24:26].sum(1) > 16))
              & (largest < pub[:, 23]) & ~solved & option[first])
    positions = torch.arange(len(owner), device=owner.device)
    other = torch.where(active[owner] & option & (positions != first[owner]))[0]
    return best, owner[other], other


def confirm_bombs(net, h, obs, legal, scores, idx, use):
    """Review only a proposed change from a pass to a bomb on a live trick.

    This verifier was trained on the *original* two choices, before reranking.
    Defer to the original pass if both preference and predicted payout fail
    to support the escalation. The closing solver still has final say.
    """
    pub = obs.public
    k = legal.rec[idx, 15]
    rows = torch.where(use & pub[:, 15].bool() & pub[:, 3].bool() & ~pub[:, 22].bool()
                       & (pub[:, 26] > 0) & (pub[:, 23] > 10)
                       & (k[:, 0] == 0) & (k[:, 1] >= 13))[0]
    veto = torch.zeros_like(use)
    if len(rows):
        pair = idx[rows]
        gap = scores[pair[:, 0]]-scores[pair[:, 1]]
        pref, _, value, _ = net(h[rows], obs.cards[rows], pub[rows], last_two(obs)[rows],
                                legal.rec[pair], gap, events=recent_plays(obs.hist[rows], obs.mask[rows]))
        veto[rows] = (pref < .25) & (value[:, 1] < value[:, 0])
    return veto


def adjust_bombs(net, margins, h, obs, legal, owner, scores, solved, *, multiple=False,
                 order_only=False):
    best, rows, other = alternatives(obs.public, legal.rec, owner, scores, solved)
    if multiple and len(rows):
        # One alternative means there is only a pass and one bomb.
        count = owner.new_zeros(len(h)).scatter_add_(0, rows, torch.ones_like(rows))
        keep = (count[rows] >= 2) & (legal.rec[best[rows, 0], 15] >= 13)
        rows, other = rows[keep], other[keep]
    if not len(rows):
        return scores
    anchors = best[rows, 0]
    pair = legal.rec[torch.stack((anchors, other), 1)]
    gap = scores[anchors]-scores[other]
    roots, index = torch.unique_consecutive(rows, return_inverse=True)
    value, _, _, _ = net(h[roots], obs.cards[roots], obs.public[roots], last_two(obs)[roots],
                         pair, gap, events=recent_plays(obs.hist[roots], obs.mask[roots]),
                         pair_to_state=index)
    # Compete against the same anchor. Apply a threshold to the winning
    # action, never fall back to a weaker bomb merely to pass a lower bar.
    high = scores.new_full((len(h),), -torch.inf).scatter_reduce_(0, rows, value, reduce='amax')
    ties = torch.where(value == high[rows], other, len(owner))
    target = owner.new_full((len(h),), len(owner)).scatter_reduce_(0, rows, ties, reduce='amin')
    first, runner = best.unbind(1)
    target = torch.where(target == len(owner), first, target)
    phase = groups(legal.rec[first, 15], legal.rec[target, 15])
    change = high > margins[phase]
    if order_only:
        change &= phase == GROUPS.index('change_bomb')
    return rerank(scores, torch.stack((first, target), 1), change, tied=scores[first] == scores[runner])
