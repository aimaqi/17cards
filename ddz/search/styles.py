"""Landlord-only counterfactuals. Never change the live farmer policies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ddz.env.types import ActionKind, PolicyView
from ddz.search.landlord import BOMBS, downside_penalty, initiative_penalty, robust_gain


def pressure(view: PolicyView) -> tuple[float, float]:
    """Smoothed reactions to the landlord, by seat. A pass can be forced.

    Only score responses to coverable-looking low singles and pairs. Ignore
    passes on a partner, auctions, and unanswerable or ambiguous table plays.
    """
    owner, passes, simple = None, 0, False
    evidence = [0., 0., 0.]
    count = [0, 0, 0]
    for row in view.hist[view.mask]:
        kind, main, actor = int(row[15]), int(row[16]), int(row[19])
        if kind > ActionKind.ROCKET:
            continue
        if owner == 0 and actor and simple:
            count[actor] += 1
            # Discount passing (the hand may lack a legal cover).
            if kind == ActionKind.PASS:
                evidence[actor] -= .75
            elif kind in BOMBS or main >= 11:
                evidence[actor] += 1.
            else:
                evidence[actor] += .15
        if kind == ActionKind.PASS:
            passes += 1
            if passes == 2:
                owner = None
        else:
            owner, passes = actor, 0
            simple = kind in (ActionKind.SINGLE, ActionKind.PAIR) and main <= 9
    return tuple(evidence[s]/(2+count[s]) for s in (1, 2))


def style_panel(view: PolicyView, size: int) -> np.ndarray:
    """Four scenarios per sampled deal. Last one follows each seat independently."""
    down, up = pressure(view)
    scenarios = np.asarray([(0, 0), (1, 1), (-1, -1), (down, up)], np.float32)
    return np.tile(scenarios, (size, 1))


def response_logits(logits, public, rec, owner, style):
    """Adjust only farmers facing the landlord. Closing moves keep priority."""
    facing = ((public[:, 16].bool() & public[:, 20].bool()) |
              (public[:, 17].bool() & public[:, 21].bool())) & public[:, 3].bool()
    kind = rec[:, 15]
    strength = rec[:, 16].float().clamp_max(14) / 14.
    cover = 4. + 3.*strength + 2.*(kind >= ActionKind.BOMB)
    adjustment = torch.where(kind == ActionKind.PASS, 0., cover)
    values = logits.float() + (style*facing)[owner] * adjustment
    # Do not incentivize a non-finishing cover over a one-shot finish.
    finish = rec[:, 18] == public[owner, 23]
    closing = torch.zeros(len(public), dtype=torch.float32, device=logits.device)
    closing.scatter_reduce_(0, owner, finish.float(), reduce='amax', include_self=True)
    return torch.where(closing[owner].bool(), logits, values)


def sacrifices_bomb(hand, move):
    if move.kind in BOMBS:
        return False
    played = move.to_numpy()[:15]
    return bool(((hand[:13] == 4) & (played[:13] > 0)).any()
                or (hand[13] and hand[14] and played[13:].any()))


@dataclass(frozen=True)
class StyleReport:
    pressure: tuple[float, float]
    gains: tuple[float, ...]
    early_losses: tuple[float, float]
    penalty: float
    approved: bool
    alternatives: int = 1


def assess(view, moves, scores, kept, early):
    """Rows for each hand are adjacent. Collapse styles before computing SE."""
    panels = scores.reshape(-1, 4, 2).astype(np.float64)
    # The frozen champion and the history-based matchup share 2/3 weight.
    average = np.average(panels, axis=1, weights=(2, 1, 1, 2))
    gaps = panels[:, :, 1] - panels[:, :, 0]
    gains = gaps.mean(0)
    se = gaps.std(0, ddof=1) / np.sqrt(len(panels))
    # Require support from the standard opponent, and reject a clear loss to
    # either stressed style. Sacrificing a bomb requires all four to gain.
    approved = (robust_gain(average) and gains[0] > 0 and (gains + se >= 0).all())
    split = (sacrifices_bomb(view.cards[0], moves[1])
             and not sacrifices_bomb(view.cards[0], moves[0]))
    if split:
        approved = approved and gains.min() > 0
    losses = np.where(early, np.maximum(-scores.astype(float), 0), 0).mean(0)
    penalty = max(0., float(losses[1]-losses[0]))
    if kept is None:
        # Spending a joker on an early cover can leave us without a later
        # entry. Require each style to support this irreversible trade.
        spends_joker = (sum(moves[1].counts[13:]) > sum(moves[0].counts[13:])
                        and moves[1].n < view.public[23] and min(view.public[24:26]) > 4)
        if spends_joker or split:
            approved = approved and (gains > se).all()
            penalty += .5*float(np.maximum(-gaps, 0).mean())
    if kept is not None:
        # Compare surrendered initiative and downside across actual trajectories,
        # not just the averaged style returns.
        penalty += initiative_penalty(scores, kept)
        # A volatile opening needs extra gain to justify replacing the prior.
        penalty += (.5 if split else .25)*float(np.maximum(-gaps, 0).mean())
    report = StyleReport(pressure(view), tuple(map(float, gains)),
                         tuple(map(float, early.mean(0))), penalty, bool(approved))
    return average, report, downside_penalty(scores)


def finalists(actions, challenger, response):
    """Compare passing and both edges of the ordinary cover range on identical deals."""
    indices = [0, challenger]
    if response:
        covers = []
        for i, move in enumerate(actions):
            if move.kind == ActionKind.PASS:
                indices.append(i)
            elif move.kind not in BOMBS:
                covers.append(i)
        if covers:
            indices.extend((min(covers, key=lambda i: actions[i].main),
                            max(covers, key=lambda i: actions[i].main)))
    return list(dict.fromkeys(indices))
