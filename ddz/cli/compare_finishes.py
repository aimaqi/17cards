"""Replay the first change to the candidate's finish per table, scoring the same focal seat."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ddz import _ddz_cpp
from ddz.cli.audit_closing import certificates, ceiling, finish, recapture_lines
from ddz.cli.response_data import results
from ddz.eval.assets import digest
from ddz.train.arena import paired_score, statistics
from ddz.train.champion import RULE, atomic_json


def compare(rows, pool, counts, strategy):
    specs = [_ddz_cpp.EpisodeSpec(i, r['seed'], RULE, [0]*3) for i,r in enumerate(rows)]
    pool.reset_prefixes(specs, [r['picks'] for r in rows])
    if not pool.is_done():
        raise ValueError('Missing terminal decisions')
    b = pool.build_train_batch(False, 1, True)
    off, rec, pub = b['offsets'][:-1], b['legal_rec'], b['public']
    slots, seats = b['episode_ids'], b['seats']
    starts = np.maximum.accumulate(np.where(np.r_[True, np.diff(slots) != 0], np.arange(len(slots)), 0))
    candidate = np.array([r['seat_policy'] for r in rows])[slots, seats] == 0
    active = candidate & pub[:, 3].astype(bool)
    original = off + b['picks']
    if strategy == 'immediate':
        allowed = rec[:, 18] == np.repeat(pub[:, 23], np.diff(b['offsets']))
    elif strategy == 'lower':
        allowed = certificates(b, True).astype(bool)
    elif strategy == 'recapture':
        allowed = certificates(b, recapture=True).astype(bool)
    else:
        raise ValueError('Unknown finish strategy')
    possible = active & np.logical_or.reduceat(allowed, off)
    counts['all'].update(tables=len(rows), choices=int(active.sum()), opportunities=int(possible.sum()))
    missed = np.flatnonzero(possible & ~allowed[original])
    delta = np.zeros(len(rows), dtype=np.int64)
    if not len(missed):
        return delta
    # Only the first change in a game contributes to its settlement.
    ix = missed[np.r_[True, np.diff(slots[missed]) != 0]]
    ids = slots[ix]
    alt = np.minimum.reduceat(np.where(allowed, np.arange(len(allowed)), len(allowed)), off)[ix]
    seeds = [rows[q]['seed'] for q in ids]
    prefixes = [rows[slots[i]]['picks'][:i-starts[i]] + [int(move-off[i])]
                for i, move in zip(ix, alt, strict=True)]
    if strategy == 'immediate':
        pool.reset_prefixes([_ddz_cpp.EpisodeSpec(i, seed, RULE, [0]*3)
                             for i, seed in enumerate(seeds)], prefixes)
        if not pool.is_done():
            raise ValueError('Expected immediate finishes')
        terminal = results(pool, seeds)
    else:
        payout = ceiling(b['cards'][ix], pub[ix])
        if strategy == 'recapture':
            # The candidate already has standard forced closes. A missed
            # forced close indicates a different baseline, so reject it.
            if np.maximum.reduceat(certificates(b), off)[ix].any():
                raise ValueError('Recapture requires a baseline with certified closing')
            terminal = recapture_lines(pool, seeds, prefixes, seats[ix], payout, 1024, exhaustive=False)
        else:
            terminal = finish(pool, seeds, prefixes, seats[ix], payout, True)
    for i, q, game in zip(ix, ids, terminal, strict=True):
        s = seats[i]
        prev = rows[q]
        j = prev['focal_seat']
        if game['reward'][s] <= 0 or game['landlord'] != prev['landlord']:
            raise ValueError('Wrong finish or auction')
        gain = game['reward'][s]-prev['reward'][s]
        delta[q] = (game['reward'][j]-prev['reward'][j])*(1 if prev['focal_policy'] == 0 else -1)
        kind = rec[original[i], 15]
        hand = b['cards'][i, 0]
        held = bool((hand[:13] == 4).any() or hand[-2:].all())
        dangerous = pub[i, 23+pub[i, 15:18].argmax()] if not pub[i, 15] else pub[i, 24:26].min()
        for name in ('all', 'landlord' if pub[i, 15] else 'farmer', 'held_bomb' if held else 'plain',
                     'bomb' if kind >= 13 else 'pass' if not kind else 'ordinary',
                     'short_opponent' if dangerous <= 2 else 'other_opponent'):
            counts.setdefault(name, Counter()).update(changed=1, better=int(gain > 0), worse=int(gain < 0),
                                                      avoided=int(prev['reward'][s] < 0),
                                                      actor=int(gain), signed=int(delta[q]))
    return delta


def review(folder, strategy, resamples):
    meta = json.loads((folder/'summary.json').read_text())
    path = folder/'matches.jsonl'
    if (not meta['valid'] or meta['mode'] not in ('free', 'shared') or meta['rule']['rule_id'] != RULE
            or meta['seed_source'] != 'development' or digest(path) != meta['matches_sha256']):
        raise ValueError('Expected a complete development match')
    pool = _ddz_cpp.EnvPool(8, 128, False)
    counts = dict(all=Counter())
    changes = []
    batch = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if paired_score(row['tables'], meta['mode']) != row['diff']:
                raise ValueError('Mismatched arena cluster')
            batch.extend(row['tables'][:6])
            if len(batch) == 1020:
                changes.append(compare(batch, pool, counts, strategy))
                batch = []
    if batch:
        changes.append(compare(batch, pool, counts, strategy))
    values = np.concatenate(changes).reshape(-1, 6).mean(1)
    if len(values) != meta['num_seeds']:
        raise ValueError('Missing seed group')
    return dict(source=meta['matches_sha256'], policy=meta['A']['sha256'], strategy=strategy,
                counts=counts, delta=statistics(values, resamples))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--strategy', choices=('immediate','lower','recapture'), required=True)
    p.add_argument('--resamples', type=int, default=3000)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.out.exists():
        p.error('Existing report')
    report = review(args.folder, args.strategy, args.resamples)
    atomic_json(args.out, report)
    print(report['counts']['all'], report['delta']['mean_diff'], report['delta']['ci95'])


if __name__ == '__main__':
    main()
