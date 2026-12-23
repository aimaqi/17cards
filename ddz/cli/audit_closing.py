"""Replay forced wins from real match traces and check passes and payout ceilings."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ddz import _ddz_cpp, _ddz_search_cpp
from ddz.cli.response_data import results
from ddz.eval.assets import digest
from ddz.train.champion import RULE, atomic_json


def certificates(b, allow_lower_bombs=False, recapture=False):
    return _ddz_search_cpp.closing_moves(b['cards'], b['public'], b['legal_rec'], b['offsets'],
                                         allow_lower_bombs, recapture)


def ceiling(cards, pub):
    hand = cards[:, 0]
    bombs = (hand[:, :13] == 4).sum(1) + (hand[:, 13:].sum(1) == 2)
    landlord = pub[:, 15:18].argmax(1)
    i = np.arange(len(pub))
    played = pub[:, 26:29]
    spring = np.where(landlord == 0, played[:, 1:].sum(1) == 0, played[i, landlord] == 1)
    doubles = pub[:, 41:48:3].astype(np.int64)+1
    base = doubles[:, 0]*np.where(landlord == 0, doubles[:, 1:].sum(1), doubles[i, landlord])
    return base << (bombs+spring+pub[:, 35:38].astype(np.int64).sum(1))


def finish(pool, seeds, prefixes, actors, expected, allow_lower_bombs=False):
    plan = [_ddz_cpp.EpisodeSpec(i, seed, RULE, [0]*3) for i, seed in enumerate(seeds)]
    pool.reset_prefixes(plan, prefixes)
    while not pool.is_done():
        b, = pool.gather_batches(False, 1)
        multiple = np.diff(b['offsets']) > 1
        if ((b['seats'] != actors[b['slot_ids']]) & multiple).any():
            raise ValueError('Another player can interrupt a certified plan')
        allowed = certificates(b, allow_lower_bombs)
        off = b['offsets'][:-1]
        if (multiple & (np.maximum.reduceat(allowed, off) == 0)).any():
            raise ValueError('No continuation for a certified plan')
        best = np.minimum.reduceat(np.where(allowed, np.arange(len(allowed)), len(allowed)), off)
        picks = np.where(multiple, best-off, 0).astype(np.int32)
        pool.step_batches(b['slot_ids'], b['seats'], picks, np.zeros(len(picks), np.float32))
    settled = results(pool, seeds)
    actual = [s['reward'][seat] for s, seat in zip(settled, actors, strict=True)]
    if not np.array_equal(actual, expected):
        raise ValueError('A certificate failed to reach its guaranteed payout')
    return settled


def recapture_lines(pool, seeds, prefixes, actors, expected, batch, *, exhaustive):
    """Play both intervening seats, then require the original forced-pass certificate."""
    ids = np.arange(len(seeds))
    for turn in (1, 2):
        children = []
        parents = []
        for lo in range(0, len(ids), batch):
            sub = ids[lo:lo+batch]
            lines = prefixes[lo:lo+batch]
            plan = [_ddz_cpp.EpisodeSpec(i, seeds[j], RULE, [0]*3) for i, j in enumerate(sub)]
            pool.reset_prefixes(plan, lines)
            if pool.active_count() != len(sub):
                raise ValueError('A recapture terminated before the reply')
            b, = pool.gather_batches(False, 1)
            if not np.array_equal((actors[sub]+turn) % 3, b['seats']):
                raise ValueError('Unexpected seat in contested trick')
            for j, prefix, width in zip(sub, lines, np.diff(b['offsets']), strict=True):
                # A single witness uses the last legal move, including an
                # overtake if possible. In the audit enumerate every option.
                for a in range(int(width) if exhaustive else 1):
                    children.append(prefix + [a if exhaustive else int(width)-1])
                    parents.append(j)
        ids = np.array(parents, dtype=np.int64)
        prefixes = children
    settled = []
    for lo in range(0, len(ids), batch):
        sub = ids[lo:lo+batch]
        games = finish(pool, [seeds[j] for j in sub], prefixes[lo:lo+batch],
                       actors[sub], expected[sub])
        settled.extend(games)
    return settled


def check(rows, pool, batch, *, all_moves=False, allow_lower_bombs=False, recapture=False):
    specs = [_ddz_cpp.EpisodeSpec(i, r['seed'], RULE, [0]*3) for i, r in enumerate(rows)]
    pool.reset_prefixes(specs, [r['picks'] for r in rows])
    if not pool.is_done():
        raise ValueError('Incomplete input table')
    b = pool.build_train_batch(False, 1, True)
    mask = certificates(b, allow_lower_bombs, recapture)
    if recapture:
        mask = mask & ~certificates(b)
    off = b['offsets'][:-1]
    ids = b['episode_ids']
    origins = np.maximum.accumulate(np.where(np.r_[True, ids[1:] != ids[:-1]], np.arange(len(ids)), 0))
    eligible = np.maximum.reduceat(mask, off).astype(bool)
    missed = eligible & (mask[off + b['picks']] == 0)
    stats = Counter(tables=len(rows), decisions=len(ids), certified=int(eligible.sum()),
                    changed=int(missed.sum()))
    if all_moves:
        flat = np.flatnonzero(mask)
        index = np.searchsorted(off, flat, side='right')-1
    else:
        index = np.flatnonzero(missed)
        flat = np.minimum.reduceat(np.where(mask, np.arange(len(mask)), len(mask)), off)[index]
    stats.update(verified=len(index))
    seats = b['seats'][index]
    ceiling_values = ceiling(b['cards'][index], b['public'][index])
    prior = b['targets'][index]
    if not allow_lower_bombs and (prior > ceiling_values).any():
        raise ValueError('Existing outcome beats the proposed upper bound')
    stats.update(improved=int((ceiling_values > prior).sum()), losses_avoided=int((prior < 0).sum()),
                 lower=int((prior > ceiling_values).sum()))
    for lo in range(0, len(index), batch):
        sl = slice(lo, lo+batch)
        subset = index[sl]
        seeds = [rows[j]['seed'] for j in ids[subset]]
        prefixes = [rows[ids[i]]['picks'][:i-origins[i]]+[int(a-off[i])]
                    for i, a in zip(subset, flat[sl], strict=True)]
        if recapture:
            settled = recapture_lines(pool, seeds, prefixes, seats[sl], ceiling_values[sl], batch,
                                     exhaustive=True)
            stats.update(verified_lines=len(settled))
        else:
            finish(pool, seeds, prefixes, seats[sl], ceiling_values[sl], allow_lower_bombs)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--all-moves', action='store_true')
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--allow-lower-bombs', action='store_true')
    variant.add_argument('--recapture', action='store_true', help='Audit only the additional contested tricks')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    m = json.loads((args.folder/'summary.json').read_text())
    path = args.folder/'matches.jsonl'
    if (not m['valid'] or m['rule']['rule_id'] != RULE or m['matches_sha256'] != digest(path)
            or args.batch < 1 or args.out.exists()):
        parser.error('Invalid input match, batch or output path')
    pool = _ddz_cpp.EnvPool(8, (args.batch+7)//8, False)
    totals = Counter()
    batch = []
    with path.open() as f:
        for line in f:
            games = json.loads(line)['tables']
            # Multiple controller assignments can follow exactly the same path.
            unique = {tuple(game['picks']): game for game in games}
            batch.extend(unique.values())
            while len(batch) >= args.batch:
                totals.update(check(batch[:args.batch], pool, args.batch, all_moves=args.all_moves,
                                    allow_lower_bombs=args.allow_lower_bombs, recapture=args.recapture))
                batch = batch[args.batch:]
    if batch:
        totals.update(check(batch, pool, args.batch, all_moves=args.all_moves,
                            allow_lower_bombs=args.allow_lower_bombs, recapture=args.recapture))
    report = dict(source=m['matches_sha256'], all_moves=args.all_moves,
                  allow_lower_bombs=args.allow_lower_bombs, recapture=args.recapture, **totals)
    atomic_json(args.out, report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
