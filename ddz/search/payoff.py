"""A student proposal is evidence for an independent check, never a forced cover."""
from dataclasses import dataclass

import numpy as np
import torch

from ddz.env.types import Action, ActionKind, ActorBatch
from ddz.nn.matchup import MatchupNet, RISK, behavior
from ddz.nn.response import features, stake
from ddz.search.defense import is_defensive


@dataclass(frozen=True)
class PayoffReport:
    cover: Action
    pass_points: float
    cover_points: float
    preference: float
    proposal: bool
    credit: float = 0.
    weights: tuple[float, ...] = ()
    losses: tuple[float, ...] = ()
    prefer_pass: bool = False

    def matches(self, move):
        return self.proposal and (move.kind == ActionKind.PASS if self.prefer_pass else move == self.cover)

    def utility_gain(self):
        gain = self.cover_points - self.pass_points
        if self.losses:
            gain -= RISK * (self.losses[1]-self.losses[0])
        return -gain if self.prefer_pass else gain


@torch.inference_mode()
def predict(model, actor, encoder, view, sel, device):
    if any(a.n == view.public[23] for a in sel.actions):
        return None
    skip = next((i for i, a in enumerate(sel.actions) if a.kind == ActionKind.PASS), None)
    if skip is None or len(sel.actions) < 2:
        return None
    i = max((i for i in range(len(sel.actions)) if i != skip),
            key=lambda j: (sel.prior_logits[j], -sel.legal_indices[j]))
    move = sel.actions[i]
    obs = encoder.actor([view], full_history=actor.cfg.uses_gru)
    b = ActorBatch(*(t.to(device) for t in (obs.cards, obs.public, obs.hist, obs.mask)))
    gap = torch.tensor([float(sel.prior_logits[i] - sel.prior_logits[skip])], device=device)
    rec = torch.from_numpy(sel.matrix[i:i+1]).to(device)
    x = features(actor.encode(b), b.cards, b.public, rec, gap)
    if isinstance(model, MatchupNet):
        evidence = torch.from_numpy(behavior(view.hist[None], view.mask[None])).to(device)
        pred, weights, _ = model.predict(x, evidence)
        values = torch.cat((pred[0, :4]*stake(b.public), pred[0, 4:], weights[0])).cpu().numpy()
        if not np.isfinite(values).all():
            return None
        passed, covered, pass_loss, cover_loss, prob, *mix = map(float, values)
        gain = covered-passed - RISK*(cover_loss-pass_loss)
        take = skip == 0 and gain > 0 and prob > .5 and is_defensive(view.cards[0], move)
        save = i == 0 and gain < 0 and prob < .5 and pass_loss < cover_loss
        return PayoffReport(move, passed, covered, prob, bool(take or save), weights=tuple(mix),
                            losses=(pass_loss, cover_loss), prefer_pass=bool(save))
    raw = model(x)[0]
    values = torch.cat((raw[:2]*stake(b.public), raw[2:].sigmoid())).cpu().numpy()
    if not np.isfinite(values).all():
        return None
    passed, covered, prob = map(float, values)
    proposal = bool(skip == 0 and covered > passed and prob > .5 and is_defensive(view.cards[0], move))
    return PayoffReport(move, passed, covered, prob, proposal)


def cover_credit(report, move, scores, early, counter):
    """At most one paired SE, and no relaxation for increased immediate losses."""
    if report is None or not report.matches(move):
        return 0.
    risk = np.where(early | counter, np.maximum(-scores.astype(float), 0.), 0.).mean(0)
    if risk[1] > risk[0]:
        return 0.
    diff = scores[:, 1].astype(float) - scores[:, 0]
    se = float(diff.std(ddof=1)/np.sqrt(len(diff)))
    return min(se, .5*max(0., report.utility_gain()))
