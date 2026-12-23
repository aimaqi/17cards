"""Behavior evidence from played cards in the landlord's public transcript."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ddz.nn.response import actor_key


def behavior(hist, mask):
    """Per farmer counts, actions when facing each role and recent play sequence."""
    rows, steps = mask.shape
    valid = mask & (hist[:, :, 15] <= 14)
    kind, main, count, actor = (hist[:, :, i] for i in (15, 16, 18, 19))
    owner = np.full(rows, 3)
    passes = np.zeros(rows, int)
    faced = np.empty((rows, steps), np.uint8)
    for t in range(steps):
        faced[:, t] = owner
        played = valid[:, t] & (kind[:, t] > 0)
        passes = np.where(played, 0, passes + valid[:, t])
        owner = np.where(played, actor[:, t], np.where(passes >= 2, 3, owner))
    parts = []
    for seat in (1, 2):
        use = valid & (actor == seat)
        played = use & (kind > 0)
        counts = [use.sum(1), played.sum(1), (played*count).sum(1)]
        counts.extend((use & (kind == k)).sum(1) for k in range(15))
        for role in (0, 3-seat, 3):
            active = use & (faced == role)
            counts.extend([active.sum(1), (active & played).sum(1),
                           (active & played & (main >= 11)).sum(1),
                           (active & (kind >= 13)).sum(1)])
        # Retain the last six events of that seat in reverse order.
        recent = np.zeros((rows, 6, 4), np.float32)
        reverse = np.cumsum(use[:, ::-1], 1)[:, ::-1] - 1
        i, t = np.where(use & (reverse < 6))
        recent[i, reverse[i, t]] = np.stack([kind[i, t]+1, main[i, t], count[i, t], faced[i, t]], 1)
        parts.append(np.concatenate([np.log1p(np.stack(counts, 1)),
                                     (recent/[5., 8., 4., 2.]).reshape(rows, -1)], 1))
    return np.stack(parts, 1).astype(np.float32)


SCHEMA = 'ddz_matchup_v1'
TEAMS = ('champion', 'douzero-adp', 'douzero-wp')
RISK = .25


class MatchupNet(nn.Module):
    """Each expert predicts two payouts, two excess losses and a cover policy."""
    def __init__(self, inputs):
        super().__init__()
        self.recognizer = nn.Sequential(nn.Linear(108, 96), nn.SiLU(), nn.Dropout(.1),
                                        nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 3))
        self.head = nn.Sequential(nn.Linear(inputs, 192), nn.SiLU(), nn.Dropout(.15),
                                  nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 15))

    def forward(self, x, evidence):
        style = self.recognizer(evidence.flatten(1))
        raw = self.head(x).reshape(-1, 3, 5)
        return style, torch.cat((raw[:, :, :2], F.softplus(raw[:, :, 2:4]), raw[:, :, 4:]), 2)

    def predict(self, x, evidence):
        style, experts = self(x, evidence)
        # No evidence means a uniform mixture, even with a biased classifier.
        n = evidence[:, :, 0].expm1().sum(1, keepdim=True)
        weights = (style.softmax(1)*n + 1./3.)/(n+1.)
        values = torch.cat((experts[:, :, :4], experts[:, :, 4:].sigmoid()), 2)
        return (values*weights[:, :, None]).sum(1), weights, values


def restore(path, actor):
    raw = torch.load(path, map_location='cpu', weights_only=True)
    if (raw['schema'] != SCHEMA or raw['actor_key'] != actor_key(actor)
            or tuple(raw['teams']) != TEAMS or raw['risk'] != RISK):
        raise ValueError('Wrong P4-8 actor, risk coefficient or farmer ordering')
    model = MatchupNet(raw['inputs'])
    model.load_state_dict(raw['model'], strict=True)
    if not all(torch.isfinite(t).all() for t in model.parameters()):
        raise ValueError('Invalid matchup weights')
    return model.eval().requires_grad_(False)
