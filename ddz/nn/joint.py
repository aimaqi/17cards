"""Joint play PPO. The deployed TeamPolicy is also the exact actor used for learning."""
from __future__ import annotations

import copy
from dataclasses import asdict

import torch
from torch import nn

from ddz.env.rules import load_rule_spec
from ddz.nn.farmers import TeamPolicy, stages as farmer_stages, GROUPS
from ddz.nn.landlord import stages as landlord_stages
from ddz.nn.model import Model
from ddz.nn.landlord_focus import FocusedTeam
from ddz.obs.schema import encoder_hash

SCHEMA = 'ddz_joint_v1'
DECISIONS = ('landlord_open', 'landlord_lead', 'landlord_follow', *GROUPS)


class JointModel(nn.Module):
    def __init__(self, cfg, *, landlord_only=False):
        super().__init__()
        self.cfg = cfg
        base = Model(cfg)
        self.landlord_only = landlord_only
        actor = FocusedTeam if landlord_only else TeamPolicy
        self.actor = actor(base.export_policy().requires_grad_(False))
        self.critic_head = base.critic_head

    def initialize_focus(self, team, source):
        """Strictly copy the selected joint champion, including its trained critic."""
        if (not self.landlord_only or source.get('schema') != SCHEMA
                or team.get('schema') != TeamPolicy.schema or team.get('farmer_cover', 'off') != 'off'
                or source.get('arch_cfg') != asdict(self.cfg) or source.get('encoder_hash') != encoder_hash()
                or source.get('rule_id') != 'classic_rob_v1'
                or source.get('rule_spec') != asdict(load_rule_spec('classic_rob_v1'))
                or any(team[k] != source[k] for k in ('arch_cfg', 'encoder_hash', 'rule_id', 'rule_spec',
                                                       'generation', 'total_rows'))):
            raise ValueError('Expected matching P4 joint champion weights')
        old = JointModel(self.cfg)
        old.load_state_dict(source['model'], strict=True)
        expected = old.actor.state_dict()
        if expected.keys() != team['model'].keys() or any(
                not torch.equal(t, team['model'][k]) for k, t in expected.items()):
            raise ValueError('Mismatched P4 champion export')
        extra = {k: v for k, v in self.state_dict().items() if k.startswith('actor.landlord_head.tactics.')}
        self.load_state_dict({**source['model'], **extra}, strict=True)
        self.validate()

    def initialize(self, team, source):
        """Import a P3 team and only the matching P2 critic. Never inherit old opponents."""
        expected = dict(arch_cfg=asdict(self.cfg), encoder_hash=encoder_hash(),
                        rule_id='classic_rob_v1', rule_spec=asdict(load_rule_spec('classic_rob_v1')))
        if (source.get('schema') != 'ddz_ckpt_v1.5' or team.get('schema') != TeamPolicy.schema
                or any(raw.get(k) != v for raw in (team, source) for k, v in expected.items())
                or any(team[k] != source[k] for k in ('generation', 'total_rows'))
                or source['next_episode_id'] != source['total_episodes'] + 1
                or team.get('farmer_cover', 'off') != 'off'):
            raise ValueError('Incompatible team or critic checkpoint')
        base = Model(self.cfg)
        base.load_state_dict(source['model'], strict=True)
        if any(not torch.equal(t, team['model'][k]) for k, t in base.export_policy().state_dict().items()):
            raise ValueError('Team and critic base weights differ')
        self.actor.load_state_dict(team['model'], strict=True)
        self.critic_head.load_state_dict(base.critic_head.state_dict(), strict=True)
        self.validate()

    def validate(self):
        if (any(not ((m > 0) & (m <= 1)).all() for m in (self.actor.mix, self.actor.farmer_mix))
                or not all(torch.isfinite(p).all() for p in self.parameters())):
            raise ValueError('Joint training requires finite parameters and active specialists')

    def encode(self, obs):
        return self.actor.encode(obs)

    def logits(self, h, obs, legal, owner=None):
        return self.actor._play(h, obs, legal, owner)

    def belief(self, h):
        return self.actor.belief_head(h)

    def value(self, h, private, score_scale=16.):
        return self.critic_head(h, private, score_scale=score_scale)

    def export_policy(self):
        return copy.deepcopy(self.actor).requires_grad_(False).eval()

    def count_parameters(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
                    deploy=sum(p.numel() for p in self.actor.parameters()),
                    trainable=sum(p.numel() for p in self.parameters() if p.requires_grad))


def decision_counts(batch):
    """Count only current-policy PLAY rows with a choice, by actual role after auction."""
    pub = batch.public
    active = pub[:, 3].bool() & (batch.offsets.diff() > 1)
    group = torch.where(pub[:, 15].bool(), landlord_stages(pub), 3 + farmer_stages(pub))
    counts = torch.bincount(group[active], minlength=len(DECISIONS))
    return dict(zip(DECISIONS, counts.tolist(), strict=True))
