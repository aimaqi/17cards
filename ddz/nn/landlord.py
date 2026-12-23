"""A public-information landlord scorer for a frozen policy backbone."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ddz.nn.export import PolicyOnly
from ddz.obs.csr import segment_owner
from ddz.obs.encoder import expand_actions

SCHEMA = 'ddz_landlord_v1'


def stages(public):
    """0 opening, 1 fresh trick, 2 response. The caller masks non-landlord rows."""
    return torch.where(public[:, 22] == 0, 2, (public[:, 26] != 0).long())


class LandlordHead(nn.Module):
    """Score every legal continuation, including passing, using the hand left behind."""
    def __init__(self, trunk_dim):
        super().__init__()
        self.register_buffer('levels', torch.arange(1, 5), persistent=False)
        self.context = nn.Sequential(nn.LayerNorm(trunk_dim), nn.Linear(trunk_dim, 96), nn.SiLU())
        # Own cards, two opponents' public discards, table and unplayed opponents' union.
        self.state = nn.Sequential(nn.Linear(96 + 300 + 3*21 + 3, 256), nn.SiLU(),
                                   nn.Linear(256, 160), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(160 + 54 + 120 + 4 + 2, 320), nn.SiLU(),
                                   nn.Linear(320, 256), nn.SiLU(), nn.Linear(256,128), nn.SiLU())
        self.out = nn.Linear(128, 3)

    def bits(self, cards):
        return (cards.unsqueeze(-1) >= self.levels).flatten(1).float()

    def forward(self, h, cards, public, rec, owner, base):
        stage = stages(public)
        hand = cards[:, 0]
        visible = torch.cat((cards[:, :1], cards[:, 2:4], cards[:, 5:7]), dim=1)
        sizes = F.one_hot(public[:, 23:26].long(), 21).flatten(1)
        state = torch.cat((self.context(h), self.bits(visible), sizes, F.one_hot(stage, 3)), dim=1)
        context = self.state(state)
        played = rec[:, :15]
        after = hand[owner] - played
        # How many singles, pairs, triples and bombs remain after each choice?
        shape = (after.unsqueeze(-1) == self.levels).sum(1).float() / 5.
        top = base.new_full((len(h),), -torch.inf)
        top.scatter_reduce_(0, owner, base, reduce='amax')
        gap = (base - top[owner]).clamp(min=-60.)
        x = torch.cat((context[owner], expand_actions(rec), self.bits(played), self.bits(after),
                       shape, (gap/12)[:,None], (gap==0).float()[:,None]), dim=1)
        hidden = self.score(x)
        scores = self.out(hidden).float()
        if hasattr(self, 'tactics'):
            scores = scores + self.tactics(hidden, cards, public, rec, owner)
        return scores.gather(1, stage[owner,None]).flatten()


class LandlordPolicy(PolicyOnly):
    """Deployment only. Preserve the source's bid, farmer and belief outputs."""
    schema = SCHEMA

    def __init__(self, base):
        super().__init__(base.cfg, base.history, base.trunk, base.play_head,
                         base.bid_head, base.belief_head)
        self.landlord_head = LandlordHead(base.cfg.trunk_dim)
        self.register_buffer('mix', torch.ones(3))

    def _play(self, h, obs, legal, owner):
        if owner is None:
            owner = segment_owner(legal.offsets, total_actions=len(legal.rec))
        base = self._logits_from_h(h, obs.cards, legal, owner)
        pub = obs.public
        specialist = self.landlord_head(h, obs.cards, pub, legal.rec, owner, base)
        alpha = self.mix[stages(pub)][owner]
        # Both the real decision and search continuations pass through this gate.
        active = ((pub[:, 3] == 1) & (pub[:, 15] == 1))[owner] & (alpha > 0)
        return torch.where(active, base*(1-alpha) + specialist*alpha, base)

    def act_logits(self, obs, legal, owner=None, *, hist_vec=None):
        return self._play(self.encode(obs, hist_vec), obs, legal, owner)

    def forward(self, obs, legal):
        h = self.encode(obs)
        return self._play(h, obs, legal, None), self.belief_head(h)

    @classmethod
    def _from_config(cls, base, raw):
        return cls(base)

    @classmethod
    def restore(cls, base, raw):
        if raw['schema'] != cls.schema or raw['rule_id'] != 'classic_rob_v1':
            raise ValueError('Invalid specialist policy')
        policy = cls._from_config(base, raw)
        policy.load_state_dict(raw['model'], strict=True)
        mixes = [policy.mix]
        if hasattr(policy, 'farmer_mix'):
            mixes.append(policy.farmer_mix)
        if (not all(((m >= 0) & (m <= 1)).all() for m in mixes)
                or not all(torch.isfinite(t).all() for t in policy.parameters())):
            raise ValueError('Invalid landlord parameters')
        return policy.eval()
