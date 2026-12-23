"""Reconstruct P5-2 decision points and both terminal payouts from their action indices."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.bench_search import replay
from ddz.cli.cooperation_data import SCHEMA, RULE, bomb_options, eligible, training_seed
from ddz.cli.landlord_data import best
from ddz.cli.response_data import results
from ddz.nn.cooperation import LANDLORD_GROUPS
from ddz.nn.evidence import recent_plays
from ddz.nn.farmers import GROUPS, stages
from ddz.nn.landlord import stages as landlord_stages
from ddz.train.champion import atomic_json
from ddz.train.paired_data import load_shard


def verify_paths(x, width, *, bomb_paths=False):
    """Require a single root, one shared reference continuation and contiguous ranks per group."""
    ranks = x['choice_rank'].astype(int)
    start = np.flatnonzero(ranks == 2)
    if bomb_paths:
        offsets = x['lengths'].cumsum()-x['lengths']
        valid = bomb_options(x['rec'])
        counts = np.add.reduceat(valid, offsets)
        p = x['public']
        if (width != 6 or (counts < 2).any() or (counts > width).any()
                or p[:, 22].any() or not (p[:, 15] & p[:, 3]).all()
                or ((p[:, 23] <= 10) & (p[:, 24:26].sum(1) <= 16)).any()
                or not valid[offsets[:, None]+x['moves']].all()
                or not (x['rec'][offsets, 15] == 0).all()):
            raise ValueError('Incorrect bomb decision group')
        size = counts[start]-1
    else:
        size = np.minimum(x['lengths'][start], width)-1
    if not np.array_equal(np.r_[0, size.cumsum()], np.r_[start, len(ranks)]):
        raise ValueError('Incomplete alternatives at a decision')
    origin = np.repeat(start, size)
    if (not np.array_equal(ranks, 2+np.arange(len(origin))-origin)
            or len(set(zip(x['deal'][start], x['pos'][start]))) != len(start)
            or any(not np.array_equal(x[k], x[k][origin]) for k in
                   ('deal', 'pos', 'public', 'cards', 'seat', 'lengths', 'h', 'down_target', 'events'))
            or not np.array_equal(x['traces'][:, 0], x['traces'][origin, 0])
            or not np.array_equal(x['rewards'][:, 0], x['rewards'][origin, 0])):
        raise ValueError('Inconsistent paths at a decision')
    return len(start)


def verify_pairs(data, row, pool, batch=2048, landlord=False, width=2, regain_paths=False, *, bomb_paths=False):
    x = {k:t.numpy() for k,t in data.items()}
    n = len(x['deal'])
    names = LANDLORD_GROUPS if landlord else GROUPS
    stage = landlord_stages if landlord else stages
    groups = dict(zip(names, torch.bincount(stage(data['public']), minlength=len(names)).tolist()))
    ends = x['lengths'].cumsum()
    starts = ends-x['lengths']
    pos = x['pos']
    traces = x['traces']
    changed = int((x['rewards'][:,0] != x['rewards'][:,1]).any(1).sum())
    if (n != row['rows'] or groups != row['decisions'] or changed != row['changed']
            or ends[-1] != len(x['rec']) or (x['lengths'] < 2).any()
            or x['deal'].min() < row['start'] or x['deal'].max() >= row['start']+row['deals']
            or (not (regain_paths or bomb_paths) and len(set(zip(x['deal'],pos))) != n)
            or not eligible(x['public'], np.r_[0, ends], x['rec'], x['deal'], row['lineup'], landlord).all()
            or (pos < 0).any() or (pos >= traces.shape[2]).any()
            or ((traces[:,0] != traces[:,1]) & (np.arange(traces.shape[2]) < pos[:,None])).any()
            or not np.array_equal(traces[np.arange(n), :, pos], x['moves'])):
        raise ValueError('Invalid fork metadata or mismatched prefix')
    rank = x.get('choice_rank', np.full(n, 2))
    if (not 2 <= width <= 8 or (width > 2) != ('choice_rank' in x) or (rank < 2).any()
            or (rank > np.minimum(width, x['lengths'])).any()
            or (width > 2 and np.bincount(rank, minlength=width+1)[2:].tolist() != row['ranks'])):
        raise ValueError('Wrong challenger ranks')
    if regain_paths and (not landlord or width < 3 or groups['regain'] != n
                         or verify_paths(x, width) != row['roots']):
        raise ValueError('Invalid re-lead groups')
    if bomb_paths and (not landlord or groups['response'] != n
                       or verify_paths(x, width, bomb_paths=True) != row['roots']):
        raise ValueError('Invalid bomb groups')
    logits = x['logits'].copy()
    for k in range(1, width+1):
        if bomb_paths and k == 2:
            logits[~bomb_options(x['rec'])] = -np.inf
        picks = best(logits, starts)
        active = (rank == k) if k > 1 else np.ones(n, dtype=bool)
        if not np.array_equal(picks[active], x['moves'][active, int(k>1)]):
            raise ValueError('Incorrect policy action rank')
        logits[starts+picks] = -np.inf
    for lo in range(0, n, batch):
        sub = slice(lo, min(n, lo+batch))
        seeds = [training_seed(int(d), landlord) for d in x['deal'][sub]]
        specs = [_ddz_cpp.EpisodeSpec(i, s, RULE, [0]*3) for i,s in enumerate(seeds)]
        prefix = [t[0,:p].tolist() for t,p in zip(traces[sub], pos[sub], strict=True)]
        pool.reset_prefixes(specs, prefix)
        b, = pool.gather_batches(True, 16)
        if 'events' in x:
            plays = recent_plays(torch.from_numpy(b['hist']), torch.from_numpy(b['mask']))
            if not np.array_equal(plays.numpy(), x['events'][sub]):
                raise ValueError('Public response history mismatch')
        recent = b['hist'][np.arange(len(seeds))[:,None], b['mask'].sum(1)[:,None]+[-2,-1], :15]
        if (not np.array_equal(b['slot_ids'], np.arange(len(seeds)))
                or not np.array_equal(b['seats'], x['seat'][sub])
                or not np.array_equal(b['public'], x['public'][sub])
                or not np.array_equal(b['cards'], x['cards'][sub])
                or not np.array_equal(recent, x['recent'][sub])
                or not np.array_equal(np.diff(b['offsets']), x['lengths'][sub])
                or not np.array_equal(b['legal_rec'], x['rec'][starts[lo]:ends[sub.stop-1]])):
            raise ValueError('Root state mismatch')
        # Sample private training targets through the separate single-table API.
        env = replay(seeds[0], prefix[0])
        target = 'down_target' if landlord else 'landlord_target'
        if not np.array_equal(env.hand_of((env.landlord+int(landlord)) % 3), x[target][lo]):
            raise ValueError('Incorrect auxiliary hand label')
        for k in (0,1):
            full = [t[t>=0].tolist() for t in traces[sub, k]]
            pool.reset_prefixes(specs, full)
            if not pool.is_done():
                raise ValueError('Truncated branch')
            settled = results(pool, seeds)
            if not np.array_equal([r['reward'] for r in settled], x['rewards'][sub,k]):
                raise ValueError('Settlement mismatch')
    return n


def collect_logs(manifest, paths):
    """Check complete, non-overlapping replay logs against the frozen shard identities."""
    rows = manifest['shards']
    verified = set()
    total = Counter()
    for path in paths:
        lines = path.read_text().splitlines()
        if len(lines) < 2:
            raise ValueError(f'Empty or interrupted audit {path}')
        counts = Counter()
        for line in lines[:-1]:
            index, key, size = line.split()
            i = int(index)
            if i in verified or not 0 <= i < len(rows):
                raise ValueError(f'Duplicate or unexpected shard {i}')
            row = rows[i]
            if row['sha256'] != key or row['rows'] != int(size):
                raise ValueError(f'Shard {i} differs from audit')
            verified.add(i)
            counts.update(shards=1, pairs=row['rows'], tables=2*row['rows'], changed=row['changed'])
        if json.loads(lines[-1]) != dict(counts):
            raise ValueError(f'Incorrect audit total {path}')
        total.update(counts)
    if not rows or len(verified) != len(rows):
        raise ValueError('Incomplete audit coverage')
    if manifest['settings'].get('regain_paths') or manifest['settings'].get('bomb_paths'):
        total['roots'] = sum(r['roots'] for r in rows)
        total['distinct_paths'] = total['roots'] + total['pairs']
    return dict(total, deals=sum(r['deals'] for r in rows), sha256=[r['sha256'] for r in rows],
                source=manifest['settings']['source'], logs=[str(p) for p in paths])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--begin', type=int, default=0)
    p.add_argument('--end', type=int)
    p.add_argument('--collect-logs', nargs='+', type=Path,
                   help='Consolidate previously replayed shards without repeating the games')
    a=p.parse_args(argv)
    torch.set_num_threads(1)
    manifest=json.loads((a.folder/'manifest.json').read_text())
    conf=manifest['settings']
    end = len(manifest['shards']) if a.end is None else a.end
    if conf['schema'] != SCHEMA or not 0 <= a.begin < end <= len(manifest['shards']):
        p.error('Invalid manifest or shard range')
    if a.collect_logs:
        if a.begin or a.end is not None:
            p.error('Audit consolidation requires the whole manifest')
        report = collect_logs(manifest, a.collect_logs)
        atomic_json(a.folder / f"audit-{report['shards']}.json", report)
        print(report['pairs'], 'pairs verified across', report['shards'], 'shards')
        return
    pool=_ddz_cpp.EnvPool(8,256,False)
    counts=Counter()
    for i,row in enumerate(manifest['shards'][a.begin:a.end], a.begin):
        if (row['file']!=f'{i:05d}.pt' or row['start']!=conf['offset']+i*conf['batch']*conf['blocks']
                or row['deals']!=conf['blocks']*conf['batch']
                or [row['lineup'],row['auction']]!=conf['lineup'][i%len(conf['lineup'])]):
            raise ValueError('Unexpected shard or deal range')
        n=verify_pairs(load_shard(a.folder,row),row,pool,landlord=conf.get('landlord', False),
                       width=conf.get('width', 2), regain_paths=conf.get('regain_paths', False),
                       bomb_paths=conf.get('bomb_paths', False))
        counts.update(shards=1,pairs=n,tables=n*2,changed=row['changed'])
        print(i,row['sha256'],n,flush=True)
    print(json.dumps(counts))


if __name__=='__main__':
    main()
