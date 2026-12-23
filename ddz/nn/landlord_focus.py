"""Public action features for P4-2. No guessed allocation of the two farmer hands."""
from __future__ import annotations

import torch
from torch import nn

from ddz.nn.farmers import TeamPolicy


def chains(hand):
    """Number of intact minimum-length windows. Two and jokers cannot be in runs."""
    return torch.stack([(hand[:, :12].unfold(1, n, 1).amin(-1) >= copies).sum(1)
                        for n, copies in ((5, 1), (3, 2), (2, 3))], 1)


def tactics(cards, public, rec, owner):
    hand = cards[:, 0]
    before = hand[owner]
    played = rec[:, :15]
    after = before - played
    kind, main, n = rec[:, 15], rec[:, 16], rec[:, 18]
    splits = (played > 0) & (after > 0)
    split = torch.stack([(splits & (before == c)).sum(1) for c in (2, 3, 4)], 1)
    runs = chains(after)
    lost = chains(hand)[owner] - runs

    # Upper bounds only. Cards of one rank may actually be split between farmers.
    unseen = cards[:, 6]
    ranks = torch.arange(15, device=cards.device)
    highest = torch.stack([((unseen >= c) * (ranks + 1)).amax(1) - 1 for c in (1, 2, 3, 4)], 1)
    tops = highest[owner]
    reserve = torch.stack([((after >= c) & (ranks > tops[:, c-1:c])).sum(1)
                           for c in (1, 2, 3, 4)], 1)
    rocket = (unseen[:, 13:] > 0).all(1)[owner]
    own_rocket = (after[:, 13:] > 0).all(1)
    split_rocket = (before[:, 13:] > 0).all(1) & ~own_rocket & (kind != 14)
    # Can a short farmer answer a single, pair or triple and immediately finish?
    sizes = public[:, 24:26][owner]
    higher = (tops[:, :3] > main[:, None]).gather(1, (kind.long()-1).clamp(0, 2)[:, None])
    danger = (sizes == n[:, None]) & higher & ((kind >= 1) & (kind <= 3))[:, None]
    flags = torch.stack((own_rocket, split_rocket, rocket, tops[:, 3] >= 0,
                         kind == 0, kind >= 13, n == public[owner, 23],
                         public[owner, 20].bool(), public[owner, 21].bool(),
                         public[:, 35:38].sum(1)[owner] >= 2), 1)
    return torch.cat((split, runs/4, lost/4, reserve, flags, sizes <= 2, danger,
                      (sizes == n[:, None]), public[owner, 35:38].float()/3,
                      public[owner, 41:48:3]), 1).float()


class TacticalResidual(nn.Module):
    """A zero-initialized correction to the three existing action scores."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128 + 35, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hidden, cards, public, rec, owner):
        x = tactics(cards, public, rec, owner)
        return self.net(torch.cat((hidden, x), 1)).float()


class FocusedTeam(TeamPolicy):
    schema = 'ddz_team_v2'

    def __init__(self, base):
        super().__init__(base)
        self.landlord_head.tactics = TacticalResidual()
        self.farmer_head.requires_grad_(False)
