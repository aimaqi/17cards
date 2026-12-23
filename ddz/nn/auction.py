"""Estimate the seat's relative benefit of YES over NO using only its own bid observation."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ddz.obs.encoder import expand_public

GROUPS = ('call', 'rob', 'double_landlord', 'double_up', 'double_down')
SCALES = (8., 10., 5., 5., 5.)


def groups(public):
    """The final landlord is known only for simultaneous doubles. Mask PLAY at the caller."""
    phase = public[:, :3].long().argmax(1)
    landlord = public[:, 15:18].long().argmax(1)
    return phase + public[:, 2]*landlord


def shape(hand):
    """Singles, short runs, bombs and high cards. Runs stop at the ace."""
    counts = hand.long()
    levels = torch.arange(1, 5, device=hand.device)
    by_count = (counts.unsqueeze(-1) == levels).sum(1)
    low = (counts[:, :8, None] == levels).sum(1)
    high = (counts[:, 10:13, None] == levels).sum(1)
    runs = torch.stack([(counts[:, :12].unfold(1, length, 1).amin(-1) >= copies).sum(1)
                        for length, copies in ((5, 1), (7, 1), (3, 2), (5, 2), (2, 3), (3, 3))], 1)
    rocket = (counts[:, 13:] > 0).all(1, keepdim=True)
    return torch.cat((by_count/4, low/4, high/2, runs/4, rocket), 1)


class AuctionNet(nn.Module):
    """Residual preference for the five kinds of pre-play decisions."""
    def __init__(self, trunk_dim, *, plans=False, strength=False):
        super().__init__()
        self.plans = plans
        extra = 12 if plans else 0
        self.strength = None
        if strength:
            from ddz.nn.bid_strength import BidStrength
            self.strength = BidStrength()
            extra += self.strength.dim
        self.register_buffer('levels', torch.arange(1, 5), persistent=False)
        self.register_buffer('scale', torch.tensor(SCALES), persistent=False)
        self.context = nn.Sequential(nn.LayerNorm(trunk_dim), nn.Linear(trunk_dim, 64), nn.SiLU())
        self.net = nn.Sequential(
            nn.Linear(64 + 120 + 109 + 19 + 5 + 3 + extra, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Dropout(.12), nn.Linear(256, 192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU())
        self.head = nn.Linear(96, len(GROUPS)*5)

    def forward(self, h, cards, public, prior, plan=None):
        group = groups(public)
        own = cards[:, 0]
        card_bits = (cards[:, (0, 4), :, None] >= self.levels).flatten(1)
        base = prior.float()/self.scale[group]
        props = torch.stack((base/3, torch.tanh(base), (base > 0).float()), 1)
        features = torch.cat((self.context(h.float()), card_bits, expand_public(public), shape(own),
                              F.one_hot(group, len(GROUPS)), props), 1)
        if self.plans:
            from ddz.nn.plans import encode_plan, plan_hands
            if plan is None:
                plan = plan_hands(own)
            features = torch.cat((features, encode_plan(plan)), 1)
        if self.strength is not None:
            features = torch.cat((features, self.strength(cards, public)), 1)
        output = self.head(self.net(features)).float().view(-1, len(GROUPS), 5)
        pred = output.gather(1, group[:, None, None].expand(-1, 1, 5)).squeeze(1)
        return base + pred[:, 0], pred[:, 1:3], pred[:, 3:5]
