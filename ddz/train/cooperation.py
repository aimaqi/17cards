"""Train on paired settlements, keeping public model inputs separate from labels."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from ddz.nn.farmers import stages
from ddz.nn.landlord import stages as landlord_stages


INPUTS = ('h','cards','public','recent','pair','gap')


def trick_outcomes(shard, pair, *, consecutive=False):
    """Training labels only. Find the next free lead or the seat finishing this trick.

    After the intervention, index zero is PASS on a live trick. Stop at the
    first two consecutive passes, before any fresh lead where zero has a
    different meaning. At the root use the actual move kind and public pass
    count, including the case that the intervention is itself the second pass.
    """
    traces = shard['traces'].numpy()
    pos = shard['pos'].numpy().astype(np.int64)
    public = shard['public'].numpy()
    n, arms, width = traces.shape
    rows = np.arange(n)
    if (arms != 2 or (pos < 0).any() or (pos >= width).any()
            or not np.array_equal(traces[rows, :, pos], shard['moves'].numpy())):
        raise ValueError('Invalid root for trick labels')
    labels = np.empty((n, 2, 4 if consecutive else 3), dtype=np.uint8)
    for arm in (0, 1):
        moves = traces[:, arm]
        root_pass = pair[:, arm, 15].numpy() == 0
        if (root_pass & public[:, 22].astype(bool)).any():
            raise ValueError('A fresh lead cannot pass')
        passed = (moves == 0) & (np.arange(width) > pos[:, None])
        passed[rows, pos] = root_pass
        stop = np.zeros_like(passed)
        stop[:, 1:] = passed[:, 1:] & passed[:, :-1]
        stop[rows, pos] = root_pass & public[:, 30].astype(bool)
        last = (moves >= 0).sum(1)-1
        terminal = ~stop.any(1)
        end = np.where(terminal, last, stop.argmax(1))
        if ((end < pos).any() or ((last <= end) & ~terminal).any()
                or (terminal & passed[rows, end]).any()):
            raise ValueError('Truncated trick')
        # The player after the second pass is the new leader. On a terminal
        # move the player who just went out is the winner instead.
        labels[:, arm, 0] = (end-pos + ~terminal) % 3 + 3*terminal
        labels[:, arm, 1] = ~terminal & ~root_pass & (end == pos+2)
        labels[:, arm, 2] = terminal & (end > pos) & (end <= pos+2)
        if consecutive:
            # A new lead can also have index zero. Skip it and search for
            # two actual passes strictly after that lead.
            second = stop & (np.arange(width) >= end[:, None]+3)
            next_turn = np.where(second.any(1), second.argmax(1)+1, last)
            labels[:, arm, 3] = ((labels[:, arm, 0] == 3) |
                                 ((labels[:, arm, 0] == 0) & ((next_turn-pos) % 3 == 0)))
    return torch.from_numpy(labels)


def payoff(public, seat, rewards, landlord_role=False):
    """Return from the acting side, in half-landlord units, including asymmetric doubles."""
    up = public[:,16].bool()
    landlord = seat if landlord_role else (seat + 2 - up.long()) % 3
    raw = rewards.gather(2, landlord[:,None,None].expand(-1,2,1)).squeeze(-1).float()/2
    if not landlord_role:
        raw = -raw
    doubles = public[:,41:48:3].long() + 1
    dl = doubles[:, 0] if landlord_role else torch.where(up, doubles[:,1], doubles[:,2])
    unit = ((dl * (doubles.sum(1)-dl)) << public[:,35:38].sum(1))/2
    if not ((rewards.sum(2)==0).all() and (raw.abs()>=unit[:,None]).all()
            and ((raw.abs()%unit[:,None])==0).all()):
        raise ValueError('Invalid paired team settlement')
    return raw, unit


def examples(shard, landlord=False):
    lengths = shard['lengths'].long()
    starts = lengths.cumsum(0)-lengths
    moves = shard['moves'].long()
    if ((lengths < 2).any() or lengths.sum() != len(shard['rec'])
            or (moves < 0).any() or (moves >= lengths[:,None]).any() or (moves[:,0]==moves[:,1]).any()):
        raise ValueError('Invalid action pair')
    pos = starts[:,None]+moves
    prior = shard['logits'][pos]
    public = shard['public']
    expected = public[:, 15] == 1 if landlord else public[:, 16:18].sum(1) == 1
    if not ((public[:,3]==1) & expected & (prior[:,0]>=prior[:,1])).all():
        raise ValueError('Unexpected role or action order')
    raw, unit = payoff(public,shard['seat'],shard['rewards'],landlord)
    hand = shard['down_target' if landlord else 'landlord_target']
    cards = shard['cards']
    first = torch.ones_like(public[:, 15], dtype=torch.long) if landlord else 2-public[:, 16].long()
    index = torch.arange(len(public))
    lower = (0 if landlord else (cards[:, 4].int()-cards[index, 1+first].int()).clamp_min(0))
    if (not (hand.sum(1) == public[index, 23+first]).all() or (hand < lower).any()
            or (hand > cards[:, 6]).any()
            or not (cards[:, 6].sum(1) == public[:, 24:26].sum(1)).all()):
        raise ValueError('Auxiliary hand is inconsistent with the observation')
    group = landlord_stages(public) if landlord else stages(public)
    return dict(h=shard['h'],cards=cards,public=public,recent=shard['recent'],
                pair=shard['rec'][pos],gap=prior[:,0]-prior[:,1],
                raw=raw,unit=unit,hand=hand,group=group)


def predict(net, b, *, report=False):
    return net(*(b[k] for k in INPUTS), plan=b.get('plan'), events=b.get('events'), report=report)


def returns(b):
    # The pre-action stake factors out of both continuations. Preserve all
    # future multipliers, including bombs, springs and asymmetrical doubles.
    value = b['raw']/b['unit'][:,None]
    return value, value[:,1]-value[:,0]


def targets(b, power=0.):
    value, delta = returns(b)
    weight = delta.abs() * b['unit'].pow(power)
    return value, delta, weight


def path_groups(ranks, width):
    """One row per root, with a missing challenger marked by -1."""
    if not 3 <= width <= 8 or ranks.ndim != 1 or not len(ranks):
        raise ValueError('Expected multiple challengers')
    start = torch.where(ranks == 2)[0]
    end = torch.cat((start[1:], start.new_tensor([len(ranks)])))
    offsets = torch.arange(width-1, device=ranks.device)
    index = start[:, None] + offsets
    valid = index < end[:, None]
    if (not torch.equal(index[valid], torch.arange(len(ranks), device=ranks.device))
            or not torch.equal(ranks.long(), (offsets+2).expand_as(index)[valid])):
        raise ValueError('Noncontiguous candidate ranks')
    return index.masked_fill(~valid, -1)


def path_batches(groups, batch):
    """Shuffle entire decision points, retaining every within-root comparison."""
    depth = groups.shape[1]
    if batch < depth:
        raise ValueError('A batch must hold a full set of challengers')
    order = torch.randperm(len(groups), device=groups.device)
    i, j = torch.triu_indices(depth, depth, offset=1, device=groups.device)
    for roots in order.split(batch//depth):
        index = groups[roots]
        valid = index >= 0
        flat = valid.flatten().long().cumsum(0).reshape_as(index)-1
        # Candidates are contiguous. A valid j guarantees a valid i < j.
        mask = valid[:, j]
        yield index[valid], (flat[:, i][mask], flat[:, j][mask])


def preference(logits, delta, stake, rivals=None):
    """Compare all moves on a deal in the same units as the anchor preference."""
    if rivals is not None:
        i, j = rivals
        # Both scores and both realized returns are relative to the SAME
        # original move. Subtraction cancels that move in each difference.
        logits = torch.cat((logits, logits[j]-logits[i]))
        delta = torch.cat((delta, delta[j]-delta[i]))
        stake = torch.cat((stake, stake[i]))
    weight = stake * delta.abs()
    ce = F.binary_cross_entropy_with_logits(logits, (delta > 0).float(), weight=weight, reduction='sum')
    return ce / weight.sum().clamp_min(1.)


def loss(net, b, power=0., regain_weight=1., *, rivals=None):
    logits, won, value, counts, trick = predict(net, b, report=True)
    actual, delta = returns(b)
    stake = b['unit'].pow(power)
    if regain_weight != 1.:
        if not net.landlord:
            raise ValueError('Regain weighting applies to the landlord only')
        stake = stake * torch.where(b['group'] == 1, regain_weight, 1.)
    # Weighted log loss learns the sign of the conditional expected difference.
    # A tie supplies the two value targets but has no preferred action.
    ce = F.binary_cross_entropy_with_logits
    pref = preference(logits, delta, stake, rivals)
    score = F.smooth_l1_loss(value, actual)
    win = ce(won, (actual>0).float())
    if net.conditional:
        probability = counts.gather(-1, b['hand'].long().unsqueeze(-1))
        # Compare to the same scale as four binary count labels per rank.
        belief = -probability.clamp_min(1e-10).log().mean()/4
    else:
        belief = ce(counts, (b['hand'].unsqueeze(-1) >= net.levels).float())
    total = pref + .35*win + .1*score + .5*belief
    parts = [pref, win, score, belief]
    if trick is not None:
        # Predict who takes the next lead (or goes out), an uncontested
        # move, an immediate exit by another seat, and any further doubling.
        # No fixed reward for keeping the lead: it can be a losing trade.
        labels = b['trick']
        lead = F.cross_entropy(trick[:, :, :6].reshape(-1, 6), labels[:, :, 0].long().flatten())
        after = (b['pair'][:, :, 15] >= 13).float() + 1
        further = (actual.abs() > after).unsqueeze(-1)
        risk = ce(trick[:, :, 6:9], torch.cat((labels[:, :, 1:3], further), 2).float())
        if net.pressure is not None:
            # Repeated initiative, immediate counter-bomb, and the two
            # tails of the settlement relative to the pre-move stake.
            tails = torch.stack((actual <= -2, actual >= 2), 2)
            risks = torch.cat((labels[:, :, 3:], tails), 2)
            risk = risk + ce(trick[:, :, 9:], risks.float())
        total = total + .10*lead + .08*risk
        parts.extend((lead, risk))
    return total, torch.stack(parts).detach()


def metrics(b, diff, power=0.):
    _, delta, weight = targets(b,power)
    raw = b['raw'][:,1]-b['raw'][:,0]
    wins = (b['raw'][:,1] > 0).float()-(b['raw'][:,0] > 0).float()
    ce = F.binary_cross_entropy_with_logits(diff,(delta>0).float(),weight=weight,reduction='sum')
    result = dict(log_loss=(ce/weight.sum().clamp_min(1.)).item(), count=len(diff))
    for margin in (0., .1, .25, .5, 1.):
        use = diff > margin
        pred = raw*use
        result[str(margin)] = dict(switch=int(use.sum()), better=int((pred>0).sum()),
                                   worse=int((pred<0).sum()), total=int((pred*2).sum())/2,
                                   unit_total=round(float((delta*use).sum()),3),
                                   wins=int((wins*use).sum()))
    return result
