"""Visible-hand decompositions computed with the simulator's own move generator."""
from __future__ import annotations

import torch


def plan_hands(hands):
    from ddz import _ddz_search_cpp
    if hands.shape[-1] != 15 or hands.dtype != torch.uint8:
        raise ValueError('Expected 15 rank counts per hand')
    flat = hands.detach().reshape(-1, 15).cpu().contiguous().numpy()
    threads = min(10, 1+len(flat)//128)
    features = _ddz_search_cpp.plan_hands(flat, threads)
    return torch.from_numpy(features.astype('int32')).reshape(*hands.shape[:-1], 10).to(hands.device)


def encode_plan(plan):
    # Minimum leads, minimum with intact bombs, retained bombs in the
    # shortest plan, low singles/pairs, all singles/pairs, largest move,
    # then log counts of long moves and high combinations.
    x = plan.float()
    turns, keep = x[..., :1], x[..., 1:2]
    return torch.cat((turns/6, keep/6, x[..., 2:3], x[..., 3:7]/3, x[..., 7:8]/8,
                      torch.log1p(x[..., 8:10])/3, (keep-turns)/2, turns == 1), -1)


def protect_closing(obs, legal, owner, scores, *, recapture=False, landlord_chain=0,
                    return_solved=False):
    """Prefer certified closes. A contested line guarantees our own bombs only."""
    from ddz.nn.closing import closing_moves
    arrays = (t.detach().cpu().contiguous().numpy()
              for t in (obs.cards, obs.public, legal.rec, legal.offsets))
    allowed = closing_moves(*arrays, recapture=recapture, landlord_chain=landlord_chain)
    if not allowed.any():
        if return_solved:
            return scores, torch.zeros(len(obs.public), device=scores.device, dtype=torch.bool)
        return scores
    safe = torch.as_tensor(allowed, device=scores.device, dtype=torch.bool)
    count = owner.new_zeros(len(obs.public)).scatter_add_(0, owner, safe.long())
    protected = scores.masked_fill((count[owner] > 0) & ~safe, -1.e4)
    return (protected, count > 0) if return_solved else protected
