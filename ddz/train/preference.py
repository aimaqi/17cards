"""Local policy improvement on paired farmer settlements, anchored to the full action list."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ddz.nn.cooperation import first_two
from ddz.nn.farmers import stages
from ddz.obs.csr import segment_log_softmax, segment_owner
from ddz.train.cooperation import examples, targets

ROWS = ('cards', 'public', 'recent', 'h', 'moves', 'raw', 'unit', 'lengths')
LEGAL = ('base', 'logits', 'rec')


def prepare(shard):
    b = examples(shard)
    return {k: b[k] if k in b else shard[k] for k in ROWS + LEGAL}


def evaluate_head(head, data, rows, off, indices):
    """Optimize the change in relative action scores, using all alternatives for anchoring."""
    owner = segment_owner(off, total_actions=len(indices))
    old = data['logits'][indices].float()
    public = data['public'][rows]
    new = head(data['h'][rows].float(), data['cards'][rows], public, data['rec'][indices],
               owner, data['base'][indices], data['recent'][rows])
    pair = off[:-1, None] + data['moves'][rows].long()
    prior = old[pair[:, 1]] - old[pair[:, 0]]
    diff = new[pair[:, 1]] - new[pair[:, 0]]
    # Compare the full distributions as well as the two evaluated moves. A
    # policy should not win the pairwise objective by promoting unrelated moves.
    old_lp = segment_log_softmax(old / 2, off, owner)
    new_lp = segment_log_softmax(new / 2, off, owner)
    kl = old.new_zeros(len(rows)).scatter_add_(0, owner, old_lp.exp()*(old_lp-new_lp))
    return new, prior, diff, kl, pair, owner


def objective(result, data, rows, power, slope, anchor):
    new, prior, diff, kl, _, _ = result
    b = {k: data[k][rows] for k in ('raw', 'unit')}
    _, delta, weight = targets(b, power)
    # The prior is confident about action choice, much less about payout.
    # Nonzero slope fits a tempered calibration of that prior. New logits
    # receive gradients only through the difference from the frozen policy.
    z = slope*prior + (diff-prior)
    loss = F.binary_cross_entropy_with_logits(z, (delta > 0).float(), reduction='none')
    pref = (loss*weight).sum()/weight.sum().clamp_min(1.)
    # Keep behavior on equal-settlement pairs close to the source.
    penalty = kl.mean() + .025*F.smooth_l1_loss(diff, prior)
    stats = torch.stack((pref, kl.mean(), (diff-prior).abs().mean())).detach()
    return pref + anchor*penalty, stats


@torch.no_grad()
def measure(result, data, rows, power, slope):
    new, prior, diff, kl, pair, owner = result
    picked = first_two(new, owner, len(rows))[:, 0]
    alt = picked == pair[:, 1]
    other = ~alt & (picked != pair[:, 0])
    b = {k: data[k][rows] for k in ('raw', 'unit')}
    _, delta, weight = targets(b, power)
    ce = F.binary_cross_entropy_with_logits(slope*prior + diff-prior, (delta > 0).float(),
                                             reduction='none')
    payoff = b['raw'][:, 1] - b['raw'][:, 0]
    wins = (b['raw'][:, 1] > 0).float() - (b['raw'][:, 0] > 0).float()
    group = stages(data['public'][rows])
    stats = torch.stack((torch.ones_like(prior), weight, ce*weight, kl, alt, other,
                         alt*payoff, alt*delta, alt*wins, (alt*payoff).square()), 1)
    return stats.new_zeros(6, stats.size(1)).scatter_add_(0, group[:, None].expand_as(stats), stats)
