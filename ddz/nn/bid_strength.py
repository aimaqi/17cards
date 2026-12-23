"""Public, deal-prior features for pre-play decisions in a single 54-card deck."""
from __future__ import annotations

from math import comb

import torch
from torch import nn
from torch.nn import functional as F


def _tails(population, copies, draw, held):
    """P(held + sampled >= k) at one rank for k from one through four."""
    mass = [comb(copies, i)*comb(population-copies, draw-i)/comb(population, draw)
            for i in range(min(copies, draw)+1)]
    return [sum(mass[max(0, k-held):]) for k in range(1, 5)]


def _rank_table():
    # States are CALL/ROB, landlord double, and either farmer double.
    # In the last state the landlord has the three known bottom cards in
    # addition to a random 17-card share of the remaining 34 cards.
    table = torch.zeros(3, 15, 5, 5, 20)
    for r in range(15):
        total = 4 if r < 13 else 1
        for own in range(total+1):
            for bottom in range(total+1):
                for state in range(3):
                    visible = bottom if state else 0
                    extra = bottom if state == 2 else 0
                    free = total-own-extra
                    if free < 0 or (state == 1 and bottom > own):
                        continue
                    n = 34 if state else 37
                    x = ([float(own >= i) for i in range(1, 5)]
                         + [float(visible >= i) for i in range(1, 5)]
                         + _tails(n, free, 0 if state else 3, own)
                         + _tails(n, free, 17, extra) + _tails(n, free, 17, 0))
                    table[state, r, own, bottom] = torch.tensor(x)
    return table


def _runs():
    """Precompute 3-card draw odds by count of gaps needing one/two/three cards."""
    odds = torch.zeros(3, 5, 5, 5)
    starts, ends, layers = [], [], []
    for copies, first, last in ((1, 5, 12), (2, 3, 10), (3, 2, 6)):
        for length in range(first, last+1):
            for start in range(13-length):
                starts.append(start)
                ends.append(start+length)
                layers.append(copies-1)
        # A rank missing d copies has 4-copies+d available in the hidden stock.
        for one, two, three in ((0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0),
                                (3, 0, 0), (1, 1, 0), (0, 0, 1)):
            if (two and copies < 2) or (three and copies < 3):
                continue
            gaps = [1]*one + [2]*two + [3]*three
            # Convolve the counts of physical completions, truncating after
            # degree 3. The other ranks can supply any unused draw slots.
            ways = [1, 0, 0, 0]
            outside = 37
            for gap in gaps:
                free = 4 - copies + gap
                outside -= free
                ways = [sum(ways[k-j]*comb(free, j) for j in range(gap, k+1)) for k in range(4)]
            odds[copies-1, one, two, three] = (
                sum(w*comb(outside, 3-k) for k, w in enumerate(ways))/comb(37, 3))
    return odds, torch.tensor(starts), torch.tensor(ends), torch.tensor(layers)


class BidStrength(nn.Module):
    """Use a neutral deal prior. The surrounding network also sees auction behavior."""
    dim = 48*3 + 64

    def __init__(self):
        super().__init__()
        odds, starts, ends, layers = _runs()
        r = torch.arange(15)
        for name, t in dict(odds=odds, starts=starts, ends=ends, layers=layers, ranks=r,
                            rank_table=_rank_table(), levels=torch.arange(1, 4),
                            flags=torch.stack((r/14, r == 11, r == 12, r == 13, r == 14), 1)).items():
            self.register_buffer(name, t, persistent=False)
        self.point = nn.Sequential(nn.Linear(33, 48), nn.SiLU())
        self.sequence = nn.Sequential(nn.Conv1d(48, 48, 3, padding=1), nn.SiLU(),
                                      nn.Conv1d(48, 48, 3, padding=1), nn.SiLU())
        self.completion = nn.Sequential(nn.Linear(len(starts), 64), nn.SiLU())

    def run_probabilities(self, hand, drawing):
        missing = self.levels[:, None] - hand[:, None, :12].long()
        counts = (missing.unsqueeze(-1) == self.levels).cumsum(2, dtype=torch.int32)
        counts = F.pad(counts, (0, 0, 1, 0))
        gaps = counts[:, self.layers, self.ends] - counts[:, self.layers, self.starts]
        one, two, three = gaps.clamp_max(4).long().unbind(2)
        pickup = self.odds[self.layers, one, two, three]
        return torch.where(drawing[:, None], pickup, (gaps.sum(2) == 0).float())

    def forward(self, cards, public):
        own = cards[:, 0]
        stage = public[:, 2].long() * (2-public[:, 15].long())
        local = self.rank_table[stage[:, None], self.ranks, own.long(), cards[:, 4].long()]
        # Expected number of stronger single, pair, triple and bomb ranks at each hidden seat.
        threats = local[:, :, 12:]
        high = F.pad(threats.flip(1).cumsum(1).flip(1)[:, 1:], (0, 0, 0, 1))
        point = self.point(torch.cat((local, high/5, self.flags.expand(len(own), -1, -1)), 2))
        sequence = self.sequence(point[:, :12].transpose(1, 2))
        p = self.run_probabilities(own, stage == 0)
        return torch.cat((point.mean(1), point.amax(1), sequence.amax(2), self.completion(p)), 1)
