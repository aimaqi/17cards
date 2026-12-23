"""Screen several bid controllers on duplicate deals with identical frozen PLAY seats.

Group tables *only* when the complete auction prefix and seed agree. The six
signed focal-seat outcomes have the same meaning as in the free-bid arena.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.cooperation_data import SOURCE, play
from ddz.cli.fit_auction import restore
from ddz.env.types import ActorBatch
from ddz.eval.assets import digest
from ddz.eval.public import fixed_bid
from ddz.nn.auction import GROUPS, groups
from ddz.train.arena import DEV_BASE, load_policy, statistics
from ddz.train.champion import RULE, atomic_json


def variants():
    return dict(base=[0.]*5, **{name: [float(i == k) for i in range(5)] for k, name in enumerate(GROUPS)},
                double=[0., 0., 1., 1., 1.], early=[1., 1., 0., 0., 0.],
                half=[.5]*5, full=[1.]*5)


@torch.inference_mode()
def bids(actor, net, b, device, mixes, opponent):
    obs = ActorBatch(*(torch.as_tensor(b[k], device=device) for k in ('cards', 'public', 'hist', 'mask')))
    if b['public'][:, 3].any() or not (np.diff(b['offsets']) == 2).all():
        raise ValueError('Expected only pending bid decisions')
    h = actor.encode(obs)
    stage = obs.public[:, :3].long().argmax(1)
    old = actor.bid_head(h)[torch.arange(len(h), device=device), stage]
    prior = old[:, 1] - old[:, 0]
    z, _, _ = net(h, obs.cards, obs.public, prior)
    g = groups(obs.public)
    shift = (z*net.scale[g]-prior)[:, None]*mixes[:, g].T*.5
    if not torch.isfinite(shift).all():
        raise ValueError('Non-finite bid preference')
    first = ((old[:, 1:2]+shift) > (old[:, :1]-shift)).int().cpu().numpy()
    other = fixed_bid(b) if opponent == 'fixed' else first[:, 0]
    return first, other


def group_auctions(pool, seeds, actor, net, device, arms, opponent, batch):
    # Each table number records its arm, focal seat and whether the candidate
    # controls one or two seats. Neither the model nor the simulator receives it.
    n = len(arms)
    mixes = torch.tensor(list(arms.values()), device=device)
    slots = np.arange(6*n)
    focal = slots % 6 // 2
    use_candidate = ((focal[:, None] == np.arange(3)) ^ (slots[:, None] % 2 == 1))
    controllers = np.where(use_candidate, slots[:, None]//6, n)
    pending = [(i, (), slots.tolist()) for i in range(len(seeds))]
    finished = []
    while pending:
        active, pending = pending, []
        for lo in range(0, len(active), batch):
            block = active[lo:lo+batch]
            specs = [_ddz_cpp.EpisodeSpec(k, seeds[i], RULE, [0]*3) for k, (i, _, _) in enumerate(block)]
            pool.reset_prefixes(specs, [prefix for _, prefix, _ in block])
            if pool.active_count() != len(block):
                raise ValueError('Auction did not terminate normally')
            b, = pool.gather_batches(True, 16)
            first, other = bids(actor, net, b, device, mixes, opponent)
            choices = np.column_stack((first, other))
            actions = choices[np.arange(len(choices))[:, None], controllers[:, b['seats']].T]
            end = np.bincount(b['slot_ids'], minlength=len(block)).cumsum()
            start = 0
            for j, (deal, prefix, members) in enumerate(block):
                double = bool(b['public'][start, 2])
                stop = end[j]
                if stop-start != (3 if double else 1):
                    raise RuntimeError('Invalid pending-seat count')
                group = defaultdict(list)
                for member in members:
                    key = tuple(actions[start:stop, member].tolist())
                    group[key].append(member)
                for key, selected in group.items():
                    (finished if double else pending).append((deal, prefix+key, selected))
                start = stop
    return finished


def matches(pool, seeds, actor, net, device, arms, opponent, batch):
    groups_by_prefix = group_auctions(pool, seeds, actor, net, device, arms, opponent, batch)
    tables = [[] for _ in seeds]
    labels = np.full((len(seeds), 6*len(arms)), -1, np.int32)
    for lo in range(0, len(groups_by_prefix), batch):
        block = groups_by_prefix[lo:lo+batch]
        deals = np.asarray([i for i, _, _ in block])
        rows = play(pool, [seeds[i] for i in deals], deals, actor, device, None, 'self', 'native',
                    [prefix for _, prefix, _ in block])
        for (i, prefix, members), row in zip(block, rows, strict=True):
            if tuple(row['picks'][:len(prefix)]) != prefix or (labels[i, members] >= 0).any():
                raise ValueError('Inconsistent duplicate match')
            labels[i, members] = len(tables[i])
            tables[i].append(row)
    if (labels < 0).any():
        raise RuntimeError('Missing auction arm')
    for seed, games, indices in zip(seeds, tables, labels, strict=True):
        yield dict(seed=seed, tables=games, indices=indices.reshape(-1, 6).tolist())


def scores(cluster, n):
    ids = np.asarray(cluster['indices'])
    rows = cluster['tables']
    if (ids.shape != (n, 6) or ids.dtype.kind not in ('i', 'u')
            or set(ids.flatten()) != set(range(len(rows))) or
            any(t['seed'] != cluster['seed'] or t['liveness_fault'] or sum(t['reward']) != 0 for t in rows)):
        raise ValueError('Invalid compressed match')
    focal = np.arange(6)//2
    rewards = np.asarray([row['reward'] for row in rows])[ids, focal]
    signs = 1-2*(np.arange(6) % 2)
    return (rewards*signs).mean(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, default=SOURCE)
    p.add_argument('--bid', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--opponent', choices=('native', 'fixed'), default='native')
    p.add_argument('--offset', type=int, required=True)
    p.add_argument('--count', type=int, default=32768)
    p.add_argument('--batch', type=int, default=1536)
    p.add_argument('--resamples', type=int, default=1500)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args(argv)
    if (args.count < 2 or min(args.batch, args.resamples) < 1 or args.offset < 0
            or args.offset + args.count > 1 << 62):
        p.error('Invalid development range')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    actor, meta = load_policy(args.policy, device)
    bid_hash = digest(args.bid)
    net, _ = restore(args.bid, meta['sha256'], device)
    pool = _ddz_cpp.EnvPool(8, (args.batch+7)//8, False)
    arms = variants()
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/'tables.jsonl'
    results, count = [], 0
    with path.open('x') as f:
        for lo in range(0, args.count, args.batch):
            start = DEV_BASE + args.offset + lo
            seeds = range(start, start+min(args.batch, args.count-lo))
            trial = matches(pool, seeds, actor, net, device, arms, args.opponent, args.batch)
            for row in trial:
                count += len(row['tables'])
                results.append(scores(row, len(arms)))
                print(json.dumps(row, separators=(',', ':')), file=f)
            print(len(results), 'deals', count, 'distinct tables', flush=True)
    if digest(args.bid) != bid_hash or digest(args.policy) != meta['sha256']:
        raise ValueError('Changed policy while playing')
    outcomes = np.asarray(results)
    report = dict(base=meta, bid=bid_hash, rule=RULE, opponent=args.opponent, arms=arms, groups=GROUPS,
                  offset=args.offset, count=args.count, batch=args.batch, device=args.device,
                  tables=count, tables_sha256=digest(path), results={})
    for i, name in enumerate(arms):
        change = statistics(outcomes[:, i]-outcomes[:, 0], args.resamples)
        report['results'][name] = dict(mean=float(outcomes[:, i].mean()), change=change)
        print(name, round(change['mean_diff'], 5), [round(x, 5) for x in change['ci95']])
    atomic_json(args.out/'summary.json', report)


if __name__ == '__main__':
    main()
