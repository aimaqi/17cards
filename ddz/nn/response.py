"""Public-state payoff and cover preference, separate from the champion policy."""
from __future__ import annotations

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from ddz.nn.landlord_focus import tactics
from ddz.obs.encoder import expand_actions


def actor_key(actor):
    h = hashlib.sha256()
    for name, t in sorted(actor.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    h.update(str(getattr(actor, 'cover', '')).encode())
    return h.hexdigest()


def stake(public):
    """Current absolute landlord payout, before future bombs and spring."""
    return (2. ** public[:, 35:38].sum(1).float() *
            (1. + public[:, 41]) * (2. + public[:, 44] + public[:, 47]))


def features(h, cards, public, move, gap):
    """One state and the champion's strongest non-pass reply. Never use a deal ID."""
    owner = torch.arange(len(public), device=public.device)
    shape = tactics(cards, public, move, owner)
    visible = cards[:, [0, 5, 6]].float().flatten(1)/4.
    after = (cards[:, 0] - move[:, :15]).float()/4.
    return torch.cat((F.layer_norm(h.float(), (h.shape[-1],)), visible, after, shape,
                      expand_actions(move), public[:, 23:26].float()/20.,
                      gap[:, None].clamp(-32, 32)/8.), dim=1)


class ResponseNet(nn.Module):
    """The first two outputs are normalized PASS and cover values. Third is a preference logit."""
    def __init__(self, inputs, width=96):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Dropout(.15),
                                 nn.Linear(width, width//2), nn.SiLU(), nn.Linear(width//2, 3))

    def forward(self, x):
        return self.net(x)


def restore(path, actor):
    raw = torch.load(path, map_location='cpu', weights_only=True)
    if raw['schema'] != 'ddz_response_v1' or raw['actor_key'] != actor_key(actor):
        raise ValueError('Expected P4-7 payoff model paired with this frozen actor')
    model = ResponseNet(raw['inputs'])
    model.load_state_dict(raw['model'], strict=True)
    if not all(torch.isfinite(t).all() for t in model.parameters()):
        raise ValueError('Invalid response parameters')
    return model.eval().requires_grad_(False)
