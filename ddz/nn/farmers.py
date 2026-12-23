"""Specialize both farmer seats on top of the frozen landlord and base policy."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ddz.nn.landlord import LandlordPolicy
from ddz.obs.csr import segment_owner
from ddz.obs.encoder import expand_actions

SCHEMA = 'ddz_team_v1'
GROUPS = ('down_lead', 'down_block', 'down_partner', 'up_lead', 'up_block', 'up_partner')


def stages(public):
    """Down plays immediately after the landlord. Up acts immediately before them."""
    up = public[:, 16].long()
    partner = ((public[:, 16] & public[:, 21]) | (public[:, 17] & public[:, 20])).long()
    return up * 3 + (1-public[:, 22].long()) + partner


def last_two(obs):
    """Last two public plays in order. Auction records, missing events and passes have no cards."""
    n = obs.mask.sum(1)
    if not obs.hist.shape[1]:
        return obs.cards.new_zeros((len(n), 2, 15))
    idx = torch.stack((n-2, n-1), 1)
    counts = obs.hist[:, :, :15].gather(1, idx.clamp_min(0).unsqueeze(-1).expand(-1,-1,15))
    return counts.masked_fill((idx < 0).unsqueeze(-1), 0)


def cover_finish(cards, public, rec, owner, logits, allow_bomb):
    """Up acts last before the landlord. Keep moves ruling out a one-play loss.

    Use only the unseen union and the remaining public bottom-card lower bound.
    Passing on our partner keeps their play live. Passing on the landlord gives
    them a fresh lead. Neither rule implies a win beyond the next turn.
    """
    count = public[:, 24].long()
    active = public[:, 3].bool() & public[:, 16].bool() & ((count == 1) | (count == 2))
    known = (cards[:, 4].int() - cards[:, 2].int()).clamp_min(0)
    unknown = cards[:, 6]
    possible = (unknown >= count[:, None]) & (known == known.sum(1, keepdim=True))
    rocket = ((count == 2) & unknown[:, 13].bool() & unknown[:, 14].bool()
              & ~known[:, :13].bool().any(1))
    highest = (possible * torch.arange(1,16,device=cards.device)).amax(1) - 1
    table_kind = public[:, 76:91].long().argmax(1)
    table_main = public[:, 91:106].long().argmax(1)
    pass_risk = public[:, 20].bool() | ((table_kind == count) & (table_main < highest))
    kind = rec[:, 15]
    risk = torch.where(kind == 0, pass_risk[owner],
                       (kind == count[owner]) & (rec[:, 16].long() < highest[owner]))
    risk &= rec[:, 18] != public[owner, 23]
    # Do not force a change if even the best legal cover can be beaten.
    cover = ~risk if allow_bomb else ~risk & (kind < 13)
    available = torch.zeros_like(count).scatter_add_(0, owner, cover.long()) > 0
    enforce = active & ~rocket & (highest >= 0) & available
    return logits.masked_fill(enforce[owner] & risk, -1.e4)


class FarmerHead(nn.Module):
    """Shared public representation with separate lead, block and teammate scores per seat."""
    def __init__(self, trunk_dim):
        super().__init__()
        self.register_buffer('levels', torch.arange(1, 5), persistent=False)
        self.context = nn.Sequential(nn.LayerNorm(trunk_dim), nn.Linear(trunk_dim, 96), nn.SiLU())
        self.state = nn.Sequential(nn.Linear(96 + 8*60 + 3*21 + 6, 384), nn.SiLU(),
                                   nn.Linear(384, 192), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(192 + 54 + 120 + 4 + 2 + 6, 320), nn.SiLU(),
                                   nn.Linear(320, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU(),
                                   nn.Linear(128, len(GROUPS)))

    def bits(self, cards):
        return (cards.unsqueeze(-1) >= self.levels).flatten(1).float()

    def forward(self, h, cards, public, rec, owner, base, recent):
        # Orient all public planes and remaining sizes as self, landlord, teammate.
        up = public[:, 16:17].bool()
        landlord = torch.where(up, cards[:, 2], cards[:, 3])
        mate = torch.where(up, cards[:, 3], cards[:, 2])
        known = (cards[:, 4].int() - landlord.int()).clamp_min(0).to(cards.dtype)
        visible = torch.stack((cards[:, 0], landlord, mate, cards[:, 5], cards[:, 6], known,
                               recent[:, 0], recent[:, 1]), dim=1)
        sizes = public[:, 23:26]
        other = torch.where(up, sizes[:, 1:], sizes[:, 1:].flip(1))
        left = torch.cat((sizes[:, :1], other), 1).long()
        phase = stages(public)
        state = torch.cat((self.context(h), self.bits(visible), F.one_hot(left, 21).flatten(1),
                           F.one_hot(phase, len(GROUPS))), 1)
        ctx = self.state(state)
        played = rec[:, :15]
        after = cards[owner, 0] - played
        shape = (after.unsqueeze(-1) == self.levels).sum(1).float()/5
        top = base.new_full((len(h),), -torch.inf)
        top.scatter_reduce_(0, owner, base, reduce='amax')
        gap = (base-top[owner]).clamp(min=-60.)
        # A single-card lead with a one-card landlord is very different
        # from a single-card lead into a teammate who can go out.
        n = rec[:, 18:19].long()
        remaining = left[owner]
        match = torch.cat((n == remaining, n > remaining), 1)
        x = torch.cat((ctx[owner], expand_actions(rec), self.bits(played), self.bits(after),
                       shape, (gap/12)[:,None], (gap == 0)[:,None], match), 1)
        return self.score(x).float().gather(1, phase[owner,None]).flatten()


class TeamPolicy(LandlordPolicy):
    schema = SCHEMA

    def __init__(self, base):
        super().__init__(base)
        if isinstance(base, LandlordPolicy):
            self.landlord_head = base.landlord_head
            self.mix.copy_(base.mix)
        self.farmer_head = FarmerHead(base.cfg.trunk_dim)
        self.register_buffer('farmer_mix', torch.ones(len(GROUPS)))
        self.cover = 'off'

    @classmethod
    def restore(cls, base, raw):
        model = super().restore(base, raw)
        model.cover = raw.get('farmer_cover', 'off')
        if model.cover not in ('all', 'plain', 'off'):
            raise ValueError('Invalid cover mode')
        return model

    def _play(self, h, obs, legal, owner):
        if owner is None:
            owner = segment_owner(legal.offsets, total_actions=len(legal.rec))
        base = super()._play(h, obs, legal, owner)
        pub = obs.public
        new = self.farmer_head(h, obs.cards, pub, legal.rec, owner, base, last_two(obs))
        alpha = self.farmer_mix[stages(pub)][owner]
        farmer = pub[:,3] & (pub[:,16] | pub[:,17])
        scores = torch.where(farmer[owner].bool() & (alpha > 0), base*(1-alpha) + new*alpha, base)
        if self.cover != 'off':
            scores = cover_finish(obs.cards, pub, legal.rec, owner, scores, self.cover == 'all')
        return scores
