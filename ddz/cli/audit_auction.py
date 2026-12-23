"""Check the public root, both completed games and simultaneous declarations on each bid fork."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.auction_data import GROUPS, RULE, SCHEMA, groups, outcomes, training_seed
from ddz.train.paired_data import load_shard
from ddz.cli.response_data import results
from ddz.eval.public import fixed_bid


def verify(data, row, pool, batch=2048):
    x = {k: t.numpy() for k, t in data.items()}
    n = len(x['deal'])
    raw = outcomes(data)
    group = groups(data['public'])
    counts = dict(zip(GROUPS, torch.bincount(group, minlength=5).tolist()))
    idx = np.arange(n)
    pos = x['pos'].astype(int)
    tr = x['traces']
    seat = x['seat']
    double = x['public'][:, 2].astype(bool)
    before = np.where(double, pos-seat, pos)
    after = before + np.where(double, 3, 1)
    if (n != row['rows'] or counts != row['decisions'] or double.sum() != 3*row['deals']
            or int((raw[:, 0] != raw[:, 1]).sum()) != row['changed']
            or not np.array_equal(np.unique(x['deal']), np.arange(row['start'], row['start']+row['deals']))
            or len(set(zip(x['deal'], pos))) != n
            or (seat < 0).any() or (seat > 2).any() or (before < 0).any() or (after > tr.shape[2]).any()
            or x['public'][:, 3].any() or (x['public'][:, 39:48:3] != 1).any()
            or not np.isfinite(x['h']).all() or not np.isfinite(x['prior']).all()):
        raise ValueError('Invalid auction root or metadata')
    columns = np.arange(tr.shape[2])
    same = (columns < after[:, None]) & (columns != pos[:, None])
    if ((tr[idx, 0, pos] != 0).any() or (tr[idx, 1, pos] != 1).any()
            or ((tr[:, 0] != tr[:, 1]) & same).any() or (x['root_redeal'] < 0).any()
            or ((tr < 0) & (columns < after[:, None, None])).any()
            or ((tr[:, :, :-1] < 0) & (tr[:, :, 1:] >= 0)).any()):
        raise ValueError('Unmatched auction prefixes')
    # All decisions from the same original game must give the same observed trace.
    same_deal = np.diff(x['deal']) == 0
    observed = tr[idx, x['original']]
    if (observed[1:][same_deal] != observed[:-1][same_deal]).any():
        raise ValueError('Mismatched original action list')
    expected = fixed_bid(x) if row['auction'] == 'fixed' else (x['prior'] > 0)
    if ((x['original'] != expected) & (np.abs(x['prior']) > 1e-4)).any():
        raise ValueError('Incorrect original auction decision')
    for lo in range(0, n, batch):
        sub = slice(lo, lo+batch)
        seeds = [training_seed(int(d)) for d in x['deal'][sub]]
        specs = [_ddz_cpp.EpisodeSpec(i, s, RULE, [0]*3) for i, s in enumerate(seeds)]
        prefix = [t[0, :p].tolist() for t, p in zip(tr[sub], before[sub], strict=True)]
        pool.reset_prefixes(specs, prefix)
        b, = pool.gather_batches(True, 16)
        rows = np.flatnonzero(b['seats'] == seat[sub][b['slot_ids']])
        length = b['mask'][rows].sum(1)
        if (not np.array_equal(b['slot_ids'][rows], np.arange(len(seeds)))
                or not np.array_equal(b['cards'][rows], x['cards'][sub])
                or not np.array_equal(b['public'][rows], x['public'][sub])
                or not np.array_equal(before[sub], 3*x['root_redeal'][sub]+length)):
            raise ValueError('Auction observation or redeal mismatch')
        for k in (0, 1):
            actions = [t[t >= 0].tolist() for t in tr[sub, k]]
            pool.reset_prefixes(specs, actions)
            if not pool.is_done():
                raise ValueError('Incomplete continuation')
            settled = results(pool, seeds)
            if (not np.array_equal([r['reward'] for r in settled], x['rewards'][sub, k])
                    or not np.array_equal([r['redeals'] for r in settled], x['redeals'][sub, k])):
                raise ValueError('Auction payout mismatch')
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--begin', type=int, default=0)
    p.add_argument('--end', type=int)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    manifest = json.loads((args.folder/'manifest.json').read_text())
    conf = manifest['settings']
    end = len(manifest['shards']) if args.end is None else args.end
    if conf['schema'] != SCHEMA or not 0 <= args.begin < end <= len(manifest['shards']):
        p.error('Invalid manifest or shard range')
    pool = _ddz_cpp.EnvPool(8, 256, False)
    totals = Counter()
    for i, row in enumerate(manifest['shards'][args.begin:end], args.begin):
        if (row['file'] != f'{i:05d}.pt' or row['start'] != conf['offset']+i*conf['batch']*conf['blocks']
                or row['deals'] != conf['batch']*conf['blocks']
                or row['auction'] != conf['lineup'][i % len(conf['lineup'])]):
            raise ValueError('Unexpected auction shard or deal range')
        n = verify(load_shard(args.folder, row), row, pool)
        totals.update(shards=1, pairs=n, tables=2*n, changed=row['changed'])
        print(i, row['sha256'], n, flush=True)
    print(json.dumps(totals))


if __name__ == '__main__':
    main()
