"""Conditional distribution of the two farmer hands, seen from the landlord."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def evidence(cards, pub, hist, mask, beta):
    """One row per rank. Passes behind a teammate and behind the landlord differ."""
    device = cards.device
    rank = torch.arange(15, device=device)
    count = cards[:, 6].long()
    delta = (beta[:, :, 0] - beta[:, :, 1]).float()
    # A constant shift across ranks cancels once the farmer's hand size is fixed.
    delta = delta - (delta * count).sum(1, keepdim=True) / count.sum(1, keepdim=True).clamp_min(1)
    features = [delta.clamp(-8, 8)/3, rank.expand_as(count)/14, (rank >= 12).expand_as(count),
                count/4, cards[:, 0]/4, cards[:, 1]/4, cards[:, 4]/4]
    kind, main, seat = (hist[:, :, i].long() for i in (15, 16, 19))
    play = mask & (kind <= 14)
    moves = play & (kind != 0)
    # Previous non-pass event. Two consecutive passes end the trick.
    tick = torch.arange(hist.shape[1], device=device)
    prev = F.pad(((tick+1)*moves).cummax(1).values[:, :-1], (1, 0)) - 1
    facing = play & (prev >= 0) & (tick - prev <= 2)
    idx = prev.clamp_min(0)
    owner = seat.gather(1, idx)
    table_kind = kind.gather(1, idx)
    higher = rank > main.gather(1, idx)[:, :, None]
    below = rank < main[:, :, None]
    for player in (1, 2):
        played = cards[:, 1+player].float()
        features.extend([played/4, F.pad(played[:, :-1], (1, 0))/4, F.pad(played[:, 1:], (0, 1))/4])
        own = seat == player
        for typ in (1, 2):
            response = own & facing & (table_kind == typ)
            passed = response & (kind == 0)
            for signal, ranks in ((passed & (owner == 0), higher), (passed & (owner != 0), higher),
                                  (response & (kind == typ), higher & below),
                                  (own & moves & ~facing & (kind == typ), below)):
                features.append((signal[:, :, None] & ranks).sum(1).clamp_max(3)/2)
        for bid in (15, 16, 17, 18, 20):
            features.append((mask & own & (kind == bid)).any(1, keepdim=True).expand_as(count))
        features.extend([pub[:, 23+player:24+player].expand_as(count)/17,
                         pub[:, 26+player:27+player].expand_as(count)/10])
    features.extend([pub[:, 35:38].sum(1, keepdim=True).expand_as(count)/4,
                     pub[:, 23:24].expand_as(count)/20])
    return torch.stack(features, -1).float()


class OpponentModel(nn.Module):
    """Learn a nonlinear correction for allocating 0..4 copies of each rank."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(45, 64), nn.SiLU(), nn.Linear(64, 48),
                                 nn.SiLU(), nn.Linear(48, 5))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features).float()


def base_scores(unseen, beta, tau):
    """Unnormalized P4-3 log weights, with indistinguishable copies counted once."""
    k = torch.arange(5, device=beta.device)
    n = unseen.long().unsqueeze(-1)
    factorial = (k.float()+1).lgamma()
    choose = factorial[n] - factorial[k] - factorial[(n-k).clamp_min(0)]
    delta = (beta[:, :, 0] - beta[:, :, 1]).float() / tau
    return (choose + delta.unsqueeze(-1)*k).masked_fill(k > n, -1e8)


def log_partition(scores, sizes):
    """Log sum over legal allocations with exactly sizes[b] cards downstream."""
    dp = scores.new_full((len(scores), 18), -1e8)
    dp[:, 0] = 0
    for row in scores.unbind(1):
        shifted = F.pad(dp, (4, 0), value=-1e8).unfold(1, 5, 1)
        dp = torch.logsumexp(shifted + row.flip(1)[:, None, :], 2)
    return dp.gather(1, sizes.long()[:, None]).squeeze(1)


def joint_loss(scores, label):
    mass = scores.gather(2, label.long().unsqueeze(-1)).sum((1, 2))
    return log_partition(scores, label.sum(1)) - mass
