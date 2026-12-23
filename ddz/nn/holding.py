"""Allocate the unseen cards between two seats, conditional on public hand sizes."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def conditional_counts(weights, sizes):
    """Marginals of rank counts given their exact sum, by polynomial products.

    Each rank contributes sum_k w[k] x^k. For a fixed rank and count k,
    the coefficient of x^(size-k) from all other ranks is its outside weight.
    Compute prefixes and suffixes together. At most 37 unseen cards and
    bounded per-rank factors exp(+-3) keep these products within FP32 range.
    """
    b, ranks, choices = weights.shape
    degree = 20
    if choices != 5 or ranks != 15:
        raise ValueError('Expected weights for 15 ranks and counts 0 through 4')
    both = torch.cat((weights, weights.flip(1)), 0)
    dp = weights.new_zeros((2*b, degree+1))
    dp[:, 0] = 1.
    before = [dp]
    for row in both[:, :-1].flip(2).unbind(1):
        terms = F.pad(dp, (4, 0)).unfold(1, 5, 1)
        dp = (terms * row[:, None]).sum(2)
        before.append(dp)
    prefix, suffix = torch.stack(before, 1).chunk(2, 0)
    index = sizes.long()[:, None, None] - torch.arange(degree+5, device=weights.device)
    # For each k, pair prefix degree i with suffix degree size-k-i.
    flip = suffix.flip(1).gather(2, index.clamp_min(0).expand(-1, ranks, -1))
    outside = flip.masked_fill(index < 0, 0.).unfold(2, degree+1, 1)
    mass = weights * (prefix.unsqueeze(2)*outside).sum(3)
    return mass / mass.sum(2, keepdim=True).clamp_min(1e-30)


class Holdings(nn.Module):
    """Predict who holds each rank from the public history and the unseen union.

    The first seat is the landlord when a farmer acts, or the downstream farmer
    when the landlord acts. The second seat always holds the complement.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer('choose', torch.tensor([
            [1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 2, 1, 0, 0],
            [1, 3, 3, 1, 0], [1, 4, 6, 4, 1]], dtype=torch.float32), persistent=False)
        self.register_buffer('k', torch.arange(5), persistent=False)
        self.register_buffer('r', torch.arange(15), persistent=False)
        self.context = nn.Sequential(nn.Linear(256, 64), nn.SiLU())
        self.point = nn.Sequential(nn.Linear(108, 64), nn.SiLU())
        self.runs = nn.Sequential(nn.Conv1d(64, 64, 3, padding=1), nn.SiLU())
        self.out = nn.Linear(64, 5)
        self.shift = nn.Linear(256, 15*5)

    def distribute(self, delta, unseen, known, size):
        """Count assignments of the remaining physical copies after reserving known cards."""
        free = unseen.long() - known.long()
        allocated = self.k - known.long().unsqueeze(-1)
        ways = self.choose[free.unsqueeze(-1), allocated.clamp_min(0)]
        ways = ways.masked_fill(allocated < 0, 0.)
        weights = ways * (3.*torch.tanh(delta.float()/3.)).exp()
        return conditional_counts(weights, size)

    def forward(self, state, visible, first_minimum, left, rank_evidence=None):
        r = self.r
        flags = torch.stack((r/14, r == 11, r == 12, r == 13, r == 14), 1)
        bits = (visible.transpose(1, 2).unsqueeze(-1) >= self.k[1:]).flatten(2)
        context = self.context(state)[:, None].expand(-1, 15, -1)
        features = torch.cat((context, bits, flags.expand(len(state), -1, -1),
                              first_minimum.unsqueeze(-1)/4,
                              left[:, None, 1:].expand(-1, 15, -1)/20), 2)
        z = self.point(features)
        if rank_evidence is not None:
            z = z + rank_evidence
        runs = self.runs(z[:, :12].transpose(1, 2)).transpose(1, 2)
        delta = self.out(z + F.pad(runs, (0, 0, 0, 3))) + self.shift(state).view(-1, 15, 5)
        return self.distribute(delta, visible[:, 5], first_minimum, left[:, 1])


def both_seats(prob, unseen):
    """Per-seat probabilities of holding at least one, two, three or four of each rank."""
    reverse = unseen.long().unsqueeze(-1) - torch.arange(5, device=prob.device)
    other = prob.gather(2, reverse.clamp_min(0)).masked_fill(reverse < 0, 0.)
    mass = torch.stack((prob, other), 1)
    return mass[..., 1:].flip(3).cumsum(3).flip(3)


def pressure(chances, after, pair, public):
    """Expected higher ranks, strongest threat and retained control for each other seat.

    A pass leaves the current table rank in play. These are features, not a
    claim that a player can answer a combination using only its highest card.
    """
    ranks = torch.arange(15, device=after.device)
    levels = torch.arange(1, 5, device=after.device)
    main = torch.where(pair[:, :, 15] == 0, public[:, 91:106].long().argmax(1)[:, None],
                       pair[:, :, 16].long())
    higher = ranks > main.unsqueeze(-1)
    threats = chances[:, None] * higher[:, :, None, :, None]
    total, peak = threats.sum(3), threats.amax(3)
    above = F.pad(chances.flip(2).cumsum(2).flip(2)[:, :, 1:], (0, 0, 0, 1))
    held = after.unsqueeze(-1) >= levels
    control = (held[:, :, None] / (1. + above[:, None])).sum(3)
    return torch.cat((total/4, peak, control/3), 3).flatten(2)
