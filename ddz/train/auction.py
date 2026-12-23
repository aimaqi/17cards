"""Counterfactual bid targets and diagnostics. Evaluate the actor's own settlement."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ddz.nn.auction import GROUPS, groups

INPUTS = ('h', 'cards', 'public', 'prior')


def forecast(net, batch):
    return net(*(batch[k] for k in INPUTS), plan=batch.get('plan'))


def targets(batch, power):
    pub = batch['public']
    # The stake already committed at the decision is public. Preserve future
    # robs, doubles, bombs and springs in both labels.
    stake = 2. ** pub[:, 35].float()
    unit = stake*(1+pub[:, 15].float())
    value = batch['raw']/unit[:, None]
    delta = value[:, 1] - value[:, 0]
    weight = delta.abs()*stake.pow(power)
    return value, delta, weight


def loss(net, batch, power):
    z, won, score = forecast(net, batch)
    value, delta, weight = targets(batch, power)
    ce = F.binary_cross_entropy_with_logits
    pref = ce(z, (delta > 0).float(), weight=weight, reduction='sum')/weight.sum().clamp_min(1.)
    # A redeal is an independent restart. Its expected score is zero, and
    # counting it as a loss here would bias the auxiliary win-rate prediction.
    valid = (value != 0).float()
    win = ce(won, (value > 0).float(), weight=valid, reduction='sum')/valid.sum().clamp_min(1.)
    payoff = F.smooth_l1_loss(score, value)
    return pref + .35*win + .05*payoff, torch.stack((pref, win, payoff)).detach()


def metrics(batch, z, power):
    _, delta, weight = targets(batch, power)
    prior = batch['prior'] > 0
    active = z > 0
    raw = batch['raw'][:, 1] - batch['raw'][:, 0]
    diff = raw*(active.float()-prior.float())
    unit = delta*(active.float()-prior.float())
    ce = F.binary_cross_entropy_with_logits(z, (delta > 0).float(), weight=weight, reduction='none')
    group = groups(batch['public'])

    def stats(mask):
        return dict(rows=int(mask.sum()), previous_yes=int(prior[mask].sum()), yes=int(active[mask].sum()),
                    changes=int(((active != prior) & mask).sum()), total=float(diff[mask].sum()),
                    units=float(unit[mask].sum()), sum_squares=float(diff[mask].square().sum()),
                    loss=float(ce[mask].sum()/weight[mask].sum().clamp_min(1.)))

    result = stats(torch.ones_like(prior))
    result['groups'] = {name: stats(group == i) for i, name in enumerate(GROUPS)}
    return result
