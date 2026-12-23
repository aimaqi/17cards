"""Landlord follow decisions. All evidence comes from public play and simulated deals."""
from dataclasses import dataclass

import numpy as np

from ddz.env.types import ActionKind
from ddz.search.landlord import BOMBS, robust_gain
from ddz.search.styles import finalists, sacrifices_bomb


def big_joker(move):
    return move.kind == ActionKind.SINGLE and move.main == 14


def critical_response(view, actions):
    return bool(2 in view.public[24:26] or (
        any(map(big_joker, actions)) and np.any(view.cards[6, :13] == 4)))


def critical_replies(view, actions, challenger):
    """Force a paired check even if the pilot selected the prior.

    Two remaining cards need not be a pair. Simulate both possibilities.
    A single big joker can only be beaten by a bomb. Without four unseen
    equal ranks neither farmer can hold one (the landlord has the big joker).
    """
    if not critical_response(view, actions):
        return [0, challenger] if challenger else []
    indices = finalists(actions, challenger, True)
    # Include a saving cover below the joker, not only the cheapest single.
    if any(map(big_joker, actions)):
        ordinary = [i for i, a in enumerate(actions) if a.kind == ActionKind.SINGLE and a.main < 14]
        if ordinary:
            indices.append(max(ordinary, key=lambda i: actions[i].main))
    if len(set(indices)) == 1:
        # PASS and bombs only, with PASS ahead. Still check the top bomb.
        indices.append(1)
    return list(dict.fromkeys(indices))


@dataclass(frozen=True)
class DefenseReport:
    early: tuple[float, float]
    counter: tuple[float, float]
    exposed_loss: tuple[float, float]
    calibrated_gain: float
    adjustment: float
    alternatives: int


def gap_scale(mean, std, slope):
    """Shrink uncertain estimates, preserving a constant paired payout."""
    if std == 0:
        return 1.
    return 1. - (1. - slope) * std**2 / (std**2 + mean**2)


def is_defensive(hand, move):
    # A bomb that can be overbombed less often also doubles the stake.
    # Do not give it, or a play breaking up a bomb, a defensive discount.
    return move.kind not in BOMBS and not sacrifices_bomb(hand, move)


def compare_replies(scores, early, counter, scale, alternatives, defensive):
    """Price first-cycle exposure in terminal points. Keep raw variance for safety."""
    payouts = scores.astype(np.float64)
    gaps = payouts[:, 1] - payouts[:, 0]
    std = float(gaps.std(ddof=1))
    se = std / np.sqrt(len(gaps))
    # A farmer may finish with a bomb. Count that trajectory once, and never
    # charge for a counter that still results in a landlord win.
    losses = np.where(early | counter, np.maximum(-payouts, 0.), 0.).mean(0)
    mean = float(gaps.mean())
    gain = mean * gap_scale(mean, std, scale)
    # A safer cover may offset the base two-SE margin, not the extra
    # multiple-comparison penalty or the worst-decile penalty.
    # It must still win on raw points even without the best deal.
    credit = 2. * float(se) if defensive else 0.
    adjustment = max(-credit, .5 * float(losses[1] - losses[0]))
    report = DefenseReport(tuple(map(float, early.mean(0))), tuple(map(float, counter.mean(0))),
                           tuple(map(float, losses)), gain, adjustment, alternatives)
    return report, robust_gain(payouts)


def stress_support(stress, report):
    """A large risk reduction may tolerate noise, never a clear stress loss."""
    if robust_gain(stress):
        return True
    if report is None or report.adjustment >= 0 or report.calibrated_gain <= 0:
        return False
    gaps = stress[:, 1].astype(float) - stress[:, 0]
    # Remove the best observation here too. Keep the decision only when
    # stress is within one SE of parity and the ordinary gain covers the loss.
    trimmed = np.delete(gaps, gaps.argmax())
    se = trimmed.std(ddof=1)/np.sqrt(len(trimmed)) if len(trimmed) > 1 else 0.
    return bool(trimmed.mean() >= -min(se, report.calibrated_gain, -report.adjustment))
