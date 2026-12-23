"""Deploy independent public bidding, farmer and landlord preferences on a frozen team."""
from __future__ import annotations

import torch

from ddz.nn.auction import AuctionNet, GROUPS, groups
from ddz.nn.cooperation import LANDLORD_GROUPS, PairNet, choice_pair, proposals, rerank
from ddz.nn.farmers import TeamPolicy, GROUPS as FARMER_GROUPS, stages
from ddz.nn.landlord import stages as landlord_stages
from ddz.obs.csr import segment_owner


class CalibratedTeam(TeamPolicy):
    schema = 'ddz_team_v3'

    def __init__(self, base, *, plans=False, pair_plans=None, landlord_plans=None,
                 pair_conditional=False, landlord_conditional=False, pair_width=2, landlord_width=2,
                 pair_evidence=False, landlord_evidence=False, bid_strength=False,
                 pair_control=False, landlord_control=False, regain_only=False, landlord_pressure=False,
                 bomb_responses=False, multiple_bombs=False, bomb_guard=False, bomb_order_only=False):
        super().__init__(base)
        self.auction = None if plans is None else AuctionNet(base.cfg.trunk_dim, plans=plans,
                                                             strength=bid_strength)
        self.register_buffer('bid_mix', torch.zeros(len(GROUPS)))
        self.certified_close = False
        self.recapture = False
        self.landlord_chain = 0
        self.bomb_pair = None
        self.multiple_bombs = multiple_bombs
        self.bomb_order_only = bomb_order_only
        self.bomb_guard = None
        if bomb_guard:
            self.bomb_guard = PairNet(base.cfg.trunk_dim, landlord=True, plans=True, conditional=True,
                                      evidence=True, control=True, pressure=True)
        if bomb_responses:
            from ddz.nn.bombs import GROUPS as BOMB_GROUPS, specialist
            self.bomb_pair = specialist(base.cfg.trunk_dim)
            self.register_buffer('bomb_margin', torch.zeros(len(BOMB_GROUPS)))
        self.pair = None
        if pair_plans is not None:
            self.pair = PairNet(base.cfg.trunk_dim, plans=pair_plans, conditional=pair_conditional,
                                width=pair_width, evidence=pair_evidence, control=pair_control)
            self.register_buffer('margin', torch.full((len(FARMER_GROUPS),), .2))
        self.landlord_pair = None
        if landlord_plans is not None:
            self.landlord_pair = PairNet(base.cfg.trunk_dim, plans=landlord_plans, landlord=True,
                                         conditional=landlord_conditional, width=landlord_width,
                                         evidence=landlord_evidence, control=landlord_control,
                                         regain_only=regain_only, pressure=landlord_pressure)
            self.register_buffer('landlord_margin', torch.full((len(LANDLORD_GROUPS),), .2))

    @classmethod
    def _from_config(cls, base, raw):
        return cls(base, plans=raw.get('bid_plans', False), pair_plans=raw.get('pair_plans'),
                   bid_strength=raw.get('bid_strength', False),
                   landlord_plans=raw.get('landlord_plans'),
                   pair_conditional=raw.get('pair_conditional', False),
                   landlord_conditional=raw.get('landlord_conditional', False),
                   pair_evidence=raw.get('pair_evidence', False),
                   landlord_evidence=raw.get('landlord_evidence', False),
                   pair_control=raw.get('pair_control', False),
                   landlord_control=raw.get('landlord_control', False),
                   landlord_pressure=raw.get('landlord_pressure', False),
                   bomb_responses=raw.get('bomb_responses', False),
                   multiple_bombs=raw.get('multiple_bombs', False),
                   bomb_order_only=raw.get('bomb_order_only', False),
                   bomb_guard=raw.get('bomb_guard', False),
                   regain_only=raw.get('regain_only', False),
                   pair_width=raw.get('pair_width', 2), landlord_width=raw.get('landlord_width', 2))

    @classmethod
    def restore(cls, base, raw):
        actor = super().restore(base, raw)
        actor.certified_close = raw.get('certified_close', False)
        actor.recapture = raw.get('recapture', False)
        actor.landlord_chain = raw.get('landlord_chain', 0)
        if (not isinstance(actor.certified_close, bool) or not isinstance(actor.recapture, bool)
                or not isinstance(actor.landlord_chain, int) or actor.landlord_chain not in (0, 1, 2, 3, 4, 5, 6)
                or (actor.landlord_chain and not actor.recapture)
                or (actor.recapture and not actor.certified_close)):
            raise ValueError('Invalid closing configuration')
        if (not ((actor.bid_mix >= 0) & (actor.bid_mix <= 1)).all()
                or (actor.auction is None and actor.bid_mix.any())):
            raise ValueError('Invalid auction mixing weights')
        if not all(isinstance(raw.get(k, False), bool) for k in
                   ('multiple_bombs', 'bomb_order_only', 'bomb_responses', 'bomb_guard')):
            raise ValueError('Invalid bomb response settings')
        if actor.bomb_order_only and not actor.multiple_bombs:
            raise ValueError('Bomb ordering requires multiple bombs')
        if actor.multiple_bombs and actor.bomb_pair is None:
            raise ValueError('Missing multiple bomb specialist')
        if ((actor.bomb_pair is not None or actor.bomb_guard is not None)
                and (not actor.landlord_chain or actor.landlord_pair is None or actor.landlord_pair.width != 2)):
            raise ValueError('Bomb responses require the full landlord policy')
        for name in ('margin', 'landlord_margin', 'bomb_margin'):
            margin = getattr(actor, name, None)
            if margin is not None and not ((margin >= 0) & torch.isfinite(margin)).all():
                raise ValueError(f'Invalid {name}')
        return actor

    def _play(self, h, obs, legal, owner):
        if owner is None:
            owner = segment_owner(legal.offsets, total_actions=len(legal.rec))
        scores = super()._play(h, obs, legal, owner)
        return self.adjust(h, obs, legal, owner, scores)

    def adjust(self, h, obs, legal, owner, scores):
        """Apply the selected experts to the unmodified P5 play scores."""
        if self.pair is not None or self.landlord_pair is not None:
            width = max(net.width for net in (self.pair, self.landlord_pair) if net is not None)
            choices = choice_pair(h, obs, legal, owner, scores, width)
            idx = choices[0][:, :2]
            tied = scores[idx[:, 0]] == scores[idx[:, 1]]
            use = torch.zeros_like(choices[1])
            if self.pair is not None:
                idx, pref, allowed = proposals(self.pair, h, obs, legal, owner, scores, choices=choices)
                use |= allowed & (pref > self.margin[stages(obs.public)])
            if self.landlord_pair is not None:
                alt, pref, allowed = proposals(self.landlord_pair, h, obs, legal, owner, scores, choices=choices)
                idx = torch.where(allowed[:, None], alt, idx)
                use |= allowed & (pref > self.landlord_margin[landlord_stages(obs.public)])
            if self.cover != 'off':
                use &= scores[idx[:, 1]] > -1.e4
            if self.bomb_guard is not None:
                from ddz.nn.bombs import confirm_bombs
                veto = confirm_bombs(self.bomb_guard, h, obs, legal, scores, idx, use)
                use &= ~veto
            scores = rerank(scores, idx, use, tied=tied)
        if self.certified_close:
            from ddz.nn.plans import protect_closing
            result = protect_closing(obs, legal, owner, scores, recapture=self.recapture,
                                     landlord_chain=self.landlord_chain, return_solved=self.bomb_pair is not None)
            if self.bomb_pair is None:
                scores = result
            else:
                from ddz.nn.bombs import adjust_bombs
                kept, solved = result
                if self.bomb_guard is not None:
                    solved |= veto
                scores = adjust_bombs(self.bomb_pair, self.bomb_margin, h, obs, legal, owner,
                                      kept, solved, multiple=self.multiple_bombs, order_only=self.bomb_order_only)
        active = obs.public[:, 3] == 0
        if self.auction is None or not active.any():
            return scores
        group = groups(obs.public)
        # Each bid row has exactly two legal indices in NO, YES order. Use
        # the first and last index so even singleton PLAY rows are in range.
        prior = scores[legal.offsets[1:].long()-1] - scores[legal.offsets[:-1].long()]
        value, _, _ = self.auction(h, obs.cards, obs.public, prior)
        scaled = value*self.auction.scale[group]
        shift = self.bid_mix[group]*(scaled-prior)*.5
        sign = torch.where(legal.rec[:, 15] % 2 == 0, 1., -1.)
        return torch.where((active & (self.bid_mix[group] > 0))[owner], scores+sign*shift[owner], scores)
