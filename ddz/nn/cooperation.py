"""Play decisions learned from paired final settlements. Inputs are visible to the actor."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ddz.nn.farmers import last_two, stages
from ddz.nn.landlord import stages as landlord_stages
from ddz.obs.encoder import expand_actions, expand_public

LANDLORD_GROUPS = ('opening', 'regain', 'response')


def ranked(logits, owner, n, width):
    """Flat indices in decreasing score order. Ties go to the earlier legal action."""
    pos = torch.arange(len(logits), device=logits.device)

    def best(scores):
        high = scores.new_full((n,), -torch.inf).scatter_reduce_(0, owner, scores, reduce='amax')
        candidates = torch.where(scores == high[owner], pos, len(pos))
        return pos.new_full((n,), len(pos)).scatter_reduce_(0, owner, candidates, reduce='amin')

    result = [best(logits)]
    for _ in range(width-1):
        logits = logits.scatter(0, result[-1], -torch.inf)
        result.append(best(logits))
    return torch.stack(result, 1)


def first_two(logits, owner, n):
    return ranked(logits, owner, n, 2)


def choice_pair(h, obs, legal, owner, logits, width=2):
    """Rank alternatives once for all seats and protect immediate finishes."""
    idx = ranked(logits, owner, len(h), width)
    pub = obs.public
    largest = torch.zeros_like(pub[:, 23]).scatter_reduce_(0, owner, legal.rec[:, 18], reduce='amax')
    eligible = pub[:, 3].bool() & (largest < pub[:, 23]) & (idx[:, 0] != idx[:, 1])
    return idx, eligible, last_two(obs)


def proposals(net, h, obs, legal, owner, logits, *, choices=None):
    """Compare the best challenger against the anchor, preserving auctions and finishes."""
    if choices is None:
        choices = choice_pair(h, obs, legal, owner, logits, net.width)
    idx, available, recent = choices
    pub = obs.public
    eligible = available & (pub[:, 15] == int(net.landlord))
    if getattr(net, 'regain_only', False):
        eligible &= landlord_stages(pub) == 1
    lengths = legal.offsets[1:]-legal.offsets[:-1]
    valid = torch.arange(1, net.width, device=h.device) < lengths[:,None]
    rows, slots = torch.where(eligible[:, None] & valid)
    scores = logits.new_full((len(h), net.width-1), -torch.inf)
    if len(rows):
        pairs = torch.stack((idx[rows, 0], idx[rows, slots+1]), 1)
        gap = logits[pairs[:, 0]]-logits[pairs[:, 1]]
        extra = {}
        roots = rows
        if getattr(net, 'regain_only', False) and net.width > 2 and not net.training:
            # All challengers at a re-lead share one public history and one
            # conditional distribution. Keep action features per comparison.
            roots = torch.where(eligible)[0]
            extra['pair_to_state'] = eligible.long().cumsum(0)[rows] - 1
        if getattr(net, 'responses', None) is not None:
            from ddz.nn.evidence import recent_plays
            extra['events'] = recent_plays(obs.hist[roots], obs.mask[roots])
        values, _, _, _ = net(h[roots], obs.cards[roots], pub[roots], recent[roots],
                              legal.rec[pairs], gap, **extra)
        scores[rows, slots] = values
    score, slot = scores.max(1)
    alternative = idx.gather(1, slot[:, None]+1)
    selected = torch.cat((idx[:, :1], alternative), 1)
    return selected, score.masked_fill(~eligible, 0.), eligible


def rerank(logits, idx, use, *, tied=None):
    """Swap the approved actions. Preserve all other legal scores."""
    first, second = idx.unbind(1)
    a, b = logits[first], logits[second]
    # If the two highest scores were equal, a swap would be a no-op.
    higher = torch.where(a == b if tied is None else tied,
                         torch.nextafter(a, torch.full_like(a, torch.inf)), a)
    out = logits.scatter(0, first, torch.where(use, b, a))
    return out.scatter(0, second, torch.where(use, higher, b))


def relative(cards, public):
    """Rotate public counts to (self, landlord, partner), whichever farmer is acting."""
    up = public[:, 16:17].bool()
    played = torch.where(up, cards[:, 2], cards[:, 3])
    partner = torch.where(up, cards[:, 3], cards[:, 2])
    floor = (cards[:, 4].int() - played.int()).clamp_min(0)
    sizes = public[:, 23:26].long()
    left = torch.cat((sizes[:, :1], torch.where(up, sizes[:, 1:], sizes[:, 1:].flip(1))), 1)
    return played, partner, floor, left


def tactics(hand, unknown, known, left, rec):
    """Rank and shape features for two alternatives. No sampled or true hidden hands."""
    ranks = torch.arange(15, device=hand.device)
    levels = torch.arange(1, 5, device=hand.device)
    played = rec[:, :, :15].long()
    kind, main, n = (rec[:, :, k].long() for k in (15, 16, 18))
    after = hand[:, None].long()-played
    before = hand[:, None].long()
    split = (after > 0) & (played > 0)
    shape = (after.unsqueeze(-1) == levels).sum(2)
    lost = (split.unsqueeze(-1) & (before.unsqueeze(-1) == levels)).sum(2)
    # A card above the highest rank in the unknown union cannot be beaten
    # by a higher card of that kind. Bombs and rockets have separate flags.
    ceiling = ((unknown[:, :, None] >= levels) * (ranks[:, None]+1)).amax(1)-1
    safe = ((after.unsqueeze(-1) >= levels)
            & (ranks[:, None] > ceiling[:, None, None, :])).sum(2)
    # Available higher ranks, separately for the landlord and teammate.
    bounds = torch.stack((unknown.long(), (unknown.long()-known).clamp_min(0), known), 1)
    higher = (ranks > main[:, :, None])[:, :, None, :, None]
    threats = ((bounds[:, None, :, :, None] >= levels) & higher).sum(3).flatten(2)
    match = torch.cat((n[:, :, None] == left[:, None], n[:, :, None] > left[:, None]), 2)
    rockets = torch.stack(((before[:, :, 13:] > 0).all(2).expand_as(n),
                           (after[:, :, 13:] > 0).all(2),
                           (unknown[:, 13:] > 0).all(1, keepdim=True).expand_as(n)), 2)
    flags = torch.stack((kind == 0, kind >= 13, main >= 11), 2)
    # A rough measure of straight options. Runs cannot use twos or jokers.
    runs = torch.stack([(after[:, :, :12].unfold(2, k, 1).amin(-1) >= c).sum(2)
                        for k, c in ((5, 1), (3, 2), (2, 3))], 2)
    return torch.cat((shape/4, lost/2, safe/3, threats/6, match, rockets, flags, runs/4), 2)


class RankFeatures(nn.Module):
    """Share local card patterns across ranks while preserving joker and two boundaries."""

    def __init__(self, conditional=False):
        super().__init__()
        self.register_buffer('ranks', torch.arange(15), persistent=False)
        self.register_buffer('levels', torch.arange(1, 5), persistent=False)
        self.features = nn.Sequential(nn.Linear(60 if conditional else 52, 48), nn.SiLU())
        self.straights = nn.Sequential(nn.Conv1d(48, 48, 3, padding=1), nn.SiLU(),
                                       nn.Conv1d(48, 48, 3, padding=1), nn.SiLU())

    def forward(self, visible, played, after, pair, chances=None):
        planes = visible[:, None].expand(-1, 2, -1, -1)
        x = torch.cat((planes, played.unsqueeze(2), after.unsqueeze(2)), 2).transpose(2, 3)
        bits = (x.unsqueeze(-1) >= self.levels).flatten(-2)
        r = self.ranks
        flags = torch.stack((r/14, r == 11, r == 12, r == 13, r == 14), 1)
        main = pair[:, :, 16:17]
        relative_rank = torch.stack((r == main, r > main, r < main), -1)
        z = torch.cat((bits, flags.expand(*bits.shape[:2], -1, -1), relative_rank), -1)
        if chances is not None:
            p = chances.transpose(1, 2).flatten(2)
            z = torch.cat((z, p[:, None].expand(-1, 2, -1, -1)), -1)
        per_rank = self.features(z).flatten(0, 1).transpose(1, 2)
        # Only the ranks 3..A can be connected by runs. Keep the other
        # three ranks in the pointwise pool, outside the convolution.
        runs = self.straights(per_rank[:, :, :12])
        both = torch.cat((per_rank.amax(2), runs.amax(2)), 1)
        return both.reshape(len(visible), 2, -1)


class PairNet(nn.Module):
    """One shared scorer for both actions and both farmers, supervised on score differences."""
    def __init__(self, trunk_dim, *, plans=False, landlord=False, conditional=False, width=2,
                 evidence=False, control=False, regain_only=False, pressure=False):
        super().__init__()
        self.plans = plans
        self.landlord = landlord
        if regain_only and not landlord:
            raise ValueError('Re-leads are restricted to the landlord')
        self.regain_only = regain_only
        self.conditional = conditional
        if evidence and not conditional:
            raise ValueError('Response evidence requires conditional holdings')
        self.responses = None
        if evidence:
            from ddz.nn.evidence import Responses
            self.responses = Responses()
        if type(width) is not int or not 2 <= width <= 8:
            raise ValueError('Expected a play width between 2 and 8')
        self.width = width
        self.groups = 3 if landlord else 6
        if plans:
            self.ranks = RankFeatures(conditional)
        self.register_buffer('levels', torch.arange(1, 5), persistent=False)
        self.context = nn.Sequential(nn.LayerNorm(trunk_dim), nn.Linear(trunk_dim,128), nn.SiLU())
        self.state = nn.Sequential(
            nn.Linear(128 + 9*60 + 109 + 63 + self.groups, 384), nn.LayerNorm(384), nn.SiLU(),
            nn.Dropout(.1), nn.Linear(384, 256), nn.SiLU())
        # Predict the opponent's rank counts from a separate label column.
        if conditional:
            from ddz.nn.holding import Holdings
            self.belief = Holdings()
        else:
            self.belief = nn.Linear(256, 60)
        extra = (120 if plans else 0) + (24 if conditional else 0)
        self.act = nn.Sequential(
            nn.Linear(256 + 60 + 54 + 120 + 39 + 3 + extra, 320),
            nn.LayerNorm(320), nn.SiLU(),
            nn.Linear(320, 192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU())
        self.control = nn.Linear(96, 9) if control else None
        self.out = nn.Linear(105 if control else 96, self.groups*3)
        if pressure and not (control and landlord):
            raise ValueError('Pressure prediction requires landlord control')
        self.pressure = nn.Linear(96, 4) if pressure else None
        self.pressure_out = nn.Linear(4, self.groups*3, bias=False) if pressure else None
        if pressure:
            nn.init.zeros_(self.pressure_out.weight)

    def bits(self, cards):
        return (cards.unsqueeze(-1) >= self.levels).flatten(-2)

    def forward(self, h, cards, public, recent, pair, gap, plan=None, events=None, *,
                report=False, pair_to_state=None):
        # Keep only the current seat's frozen encoder, observation and policy scores.
        if self.landlord:
            first, second = cards[:, 2], cards[:, 3]
            known = torch.zeros_like(first)
            left = public[:, 23:26].long()
            bottom = cards[:, 4]
            phase = landlord_stages(public)
        else:
            first, second, known, left = relative(cards, public)
            bottom = known
            phase = stages(public)
        hand, unknown = cards[:, 0], cards[:, 6]
        visible = torch.stack((hand, cards[:,1], first, second, cards[:,5], unknown,
                               bottom, recent[:,0], recent[:,1]), 1)
        features = torch.cat((self.context(h.float()), self.bits(visible).flatten(1),
                              expand_public(public), F.one_hot(left, 21).flatten(1),
                              F.one_hot(phase, self.groups)), 1)
        state = self.state(features)
        rank_evidence = None
        if self.responses is not None:
            if events is None:
                raise ValueError('Missing public response history')
            summary, rank_evidence = self.responses(events, public)
            state = state + summary
        chances = None
        if self.conditional:
            from ddz.nn.holding import both_seats, pressure
            counts = self.belief(state, visible, known, left, rank_evidence)
            chances = both_seats(counts, unknown)
            belief = chances[:, 0].flatten(1)
        else:
            counts = self.belief(state).float().reshape(-1, 15, 4)
            belief = counts.sigmoid().flatten(1)
        ctx = torch.cat((state, belief), 1)
        if pair_to_state is not None:
            ctx, counts, phase, public, visible, known, left = (
                x[pair_to_state] for x in (ctx, counts, phase, public, visible, known, left))
            hand, unknown = visible[:, 0], visible[:, 5]
            if chances is not None:
                chances = chances[pair_to_state]
        played = pair[:, :, :15]
        after = hand[:, None].int() - played.int()
        margin = torch.stack((torch.zeros_like(gap), gap.float().clamp(0,60)), 1)
        prior = torch.stack((margin/12, torch.log1p(margin)/3, margin == 0), 2)
        x = torch.cat((ctx[:,None].expand(-1,2,-1), expand_actions(pair), self.bits(played),
                       self.bits(after), tactics(hand, unknown, known, left, pair), prior), 2)
        if chances is not None:
            x = torch.cat((x, pressure(chances, after, pair, public)), 2)
        if self.plans:
            from ddz.nn.plans import plan_hands, encode_plan
            if plan is None:
                plan = plan_hands(after.to(torch.uint8))
            shape = encode_plan(plan)
            ranks = self.ranks(visible, played, after, pair, chances)
            x = torch.cat((x, shape, shape-shape.flip(1), ranks), 2)
        features = self.act(x)
        trick = None
        if self.control is not None:
            # The actor sees predictions from this public state only. The
            # actual replies are separate labels used by the training loss.
            trick = self.control(features).float()
            features = torch.cat((features, trick[:, :, :6].softmax(2), trick[:, :, 6:].sigmoid()), 2)
        scores = self.out(features).float()
        if self.pressure is not None:
            risk = self.pressure(features[:, :, :96]).float()
            trick = torch.cat((trick, risk), 2)
            scores = scores + self.pressure_out(risk.sigmoid()).float()
        scores = scores.reshape(-1,2,self.groups,3)
        vals = scores.gather(2, phase[:,None,None,None].expand(-1,2,1,3)).squeeze(2)
        result = vals[:,1,0]-vals[:,0,0], vals[:,:,1], vals[:,:,2], counts
        return (*result, trick) if report else result
