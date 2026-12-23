"""Learn rank evidence from earlier leads, passes and replies on the public table."""
from __future__ import annotations

import torch
from torch import nn


WINDOW = 32
PAD = 15


def recent_plays(hist, mask):
    """Most recent plays first, plus two older events to reconstruct the table.

    The newest event was made by seat 2 relative to the player about to
    act. PLAY rotates on passes too. Auction events are never used as plays.
    """
    if not hist.shape[1]:
        return hist.new_full((len(hist), WINDOW+2, 3), PAD)
    idx = mask.sum(1)[:, None] - 1 - torch.arange(WINDOW+2, device=mask.device)
    columns = hist[:, :, 15:19].gather(1, idx.clamp_min(0).unsqueeze(-1).expand(-1, -1, 4))
    active = (idx >= 0) & (columns[:, :, 0] < PAD)
    events = torch.cat((columns[:, :, :2], columns[:, :, 3:]), 2)
    return events.masked_fill(~active.unsqueeze(-1), PAD)


def table_before(events):
    """Recover the live action before each play, including one intervening pass."""
    one = events[:, 1:-1, :2]
    two = events[:, 2:, :2]
    passed = one[:, :, :1] == 0
    table = torch.where(passed, two, one)
    # Two passes clear a trick. Missing history is padded, never an observed pass.
    empty = (table[:, :, 0] == 0) | (table[:, :, 0] == PAD)
    return table.masked_fill(empty.unsqueeze(-1), PAD), passed.squeeze(-1) & ~empty


class Responses(nn.Module):
    """Relate each play to what it beat and the ranks that player skipped.

    A pass is soft evidence learned from the outcomes and hand labels. It
    never rules out a particular card, including when a teammate is leading.
    """
    def __init__(self):
        super().__init__()
        age = torch.arange(WINDOW)
        self.register_buffer('age', age, persistent=False)
        self.register_buffer('seats', torch.arange(3), persistent=False)
        self.register_buffer('codes', torch.arange(16), persistent=False)
        # Four 16-way rank/kind columns, two seat columns, relative landlord,
        # three sizes, cards shed, recency and one intervening pass.
        self.event = nn.Sequential(nn.Linear(79, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU())
        self.summary = nn.Linear(48, 256, bias=False)
        self.local = nn.Linear(48, 64, bias=False)

    def forward(self, events, public):
        table, passed = table_before(events)
        action = events[:, :WINDOW]
        kind, main, n = action.unbind(2)
        valid = kind < PAD
        main = main.masked_fill(kind == 0, PAD)
        who = (2-self.age) % 3
        seat = (who[:, None] == self.seats).expand(len(action), -1, -1)
        owner = (who - 1 - passed.long()) % 3
        previous = (owner[:, :, None] == self.seats) & (table[:, :, :1] != PAD)
        # Reverse public card counts to the moment before each action.
        played = (n * valid).unsqueeze(-1) * seat
        sizes = public[:, None, 23:26] + played.cumsum(1, dtype=torch.int32)
        landlord = public[:, None, 15:18].expand_as(seat)
        codes = torch.stack((kind, main, table[:, :, 0], table[:, :, 1]), 2)
        bits = (codes.unsqueeze(-1) == self.codes).flatten(2)
        age = self.age.expand_as(n)
        misc = torch.stack((n/20, age/WINDOW, passed), 2)
        x = torch.cat((bits, seat, previous, landlord, sizes/20, misc), 2)
        z = self.event(x) * valid.unsqueeze(-1)
        # Sum only the information relevant to a particular rank. On a lead
        # the lower bound is open, and on a pass the upper bound is open.
        r = self.codes[:15]
        a = main.unsqueeze(-1)
        b = table[:, :, 1:2]
        skipped = ((r > b) | (b == PAD)) & (r < a)
        masks = torch.stack((r == a, r == b, skipped), 1).flatten(0, 1)
        channels = z.view(len(z), WINDOW, 3, 16).transpose(1, 2).flatten(0, 1)
        pooled = torch.bmm(masks.transpose(1, 2).to(z.dtype), channels)
        ranks = pooled.view(len(z), 3, 15, 16).transpose(1, 2).flatten(2)
        return self.summary(z.sum(1)/4), self.local(ranks)
