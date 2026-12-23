"""Verify paired play trials and attribute score changes to the first different move."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.cooperation_data import eligible
from ddz.cli.response_data import results
from ddz.eval.assets import digest
from ddz.nn.cooperation import LANDLORD_GROUPS
from ddz.nn.farmers import GROUPS, stages
from ddz.nn.landlord import stages as landlord_stages
from ddz.train.arena import DEV_BASE, statistics
from ddz.train.champion import RULE, atomic_json


def replay(pool, rows):
    specs = [_ddz_cpp.EpisodeSpec(i, r['seed'], RULE, [0]*3) for i, r in enumerate(rows)]
    pool.reset_prefixes(specs, [r['picks'] for r in rows])
    if not pool.is_done():
        raise ValueError('Truncated table')
    for a, b in zip(rows, results(pool, [r['seed'] for r in rows]), strict=True):
        if any(a[k] != b[k] for k in ('seed', 'reward', 'landlord', 'redeals', 'robs', 'bombs',
                                      'rockets', 'spring', 'liveness_fault', 'picks')):
            raise ValueError('Replay mismatch')


def attribution(pool, mismatches, meta, counts):
    if not mismatches:
        return
    specs = [_ddz_cpp.EpisodeSpec(i, a['seed'], RULE, [0]*3) for i, (_, a, _) in enumerate(mismatches)]
    pos = [next(i for i, (u, v) in enumerate(zip(a['picks'], b['picks'])) if u != v)
           for _, a, b in mismatches]
    pool.reset_prefixes(specs, [a['picks'][:p] for (_, a, _), p in zip(mismatches, pos)])
    obs, = pool.gather_batches(False, 2)
    off, rec, pub = obs['offsets'], obs['legal_rec'], obs['public']
    deal = np.array([a['seed']-DEV_BASE for _, a, _ in mismatches])
    landlord = meta['score'] == 'landlord_half'
    if not eligible(pub, off, rec, deal, meta['lineup'], landlord).all():
        raise ValueError('First change outside allowed decisions')
    phase = (landlord_stages if landlord else stages)(torch.from_numpy(pub)).numpy()
    for i, (arm, a, b) in enumerate(mismatches):
        if not meta['arms'][arm][0] & (1 << int(phase[i])):
            raise ValueError('First change outside tested stages')
        p = pos[i]
        x = rec[off[i]+a['picks'][p], 15]
        y = rec[off[i]+b['picks'][p], 15]
        delta = a['reward'][a['landlord']] - b['reward'][b['landlord']]
        if landlord:
            delta = -delta
        tags = [meta['groups'][phase[i]]]
        if x == 0 or y == 0:
            tags.append('take' if x == 0 else 'pass')
        if x >= 13 or y >= 13:
            tags.append('bomb')
        if pub[i, 24:26].min() <= 2:
            tags.append('short')
        for tag in tags:
            counts[arm].setdefault(tag, Counter()).update(deals=1, total_team_delta=delta,
                                                         better=int(delta > 0), worse=int(delta < 0))


def review(folder, resamples=2000):
    meta = json.loads((folder/'summary.json').read_text())
    path = folder/'tables.jsonl'
    arms = list(meta['arms'])
    landlord = meta['score'] == 'landlord_half'
    groups = LANDLORD_GROUPS if landlord else GROUPS
    if (not arms or arms[0] != 'base' or meta['rule'] != RULE
            or meta['score'] not in ('farmer_team_per_seat', 'landlord_half')
            or list(groups) != meta['groups']
            or digest(path) != meta['tables_sha256']):
        raise ValueError('Wrong play trial')
    pool = _ddz_cpp.EnvPool(8, 256, False)
    scores, stake, pending, mismatches = [], [], [], []
    attribution_counts = {k: {} for k in arms}
    with path.open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if list(row) != arms:
                raise ValueError('Incorrect arm order')
            a = row['base']
            costs = []
            for arm, b in row.items():
                if (b['seed'] != DEV_BASE+meta['offset']+i or b['rule_id'] != RULE
                        or any(b[k] != a[k] for k in ('landlord', 'redeals', 'robs'))):
                    raise ValueError('Incorrect seed or auction')
                current = b['reward'][a['landlord']]
                mult = abs(current)/(2 << (b['bombs']+b['rockets']+int(b['spring'])))
                if arm == 'base':
                    stake.append(mult)
                elif mult != stake[-1]:
                    raise ValueError('Different pre-play stake')
                costs.append((current if landlord else -current)/2)
                if a['picks'] != b['picks']:
                    mismatches.append((arm, a, b))
                pending.append(b)
            scores.append(costs)
            if len(pending) >= 2048:
                replay(pool, pending[:2048])
                pending = pending[2048:]
            if len(mismatches) >= 2048:
                attribution(pool, mismatches[:2048], meta, attribution_counts)
                mismatches = mismatches[2048:]
    if pending:
        replay(pool, pending)
    attribution(pool, mismatches, meta, attribution_counts)
    if len(scores) != meta['count'] or meta['tables'] != len(scores)*len(arms):
        raise ValueError('Incorrect table count')
    high = np.asarray(stake) >= 4
    raw = np.asarray(scores)
    report = dict(source=meta['tables_sha256'], tables=meta['tables'], deals=meta['count'],
                  high=int(high.sum()), changes=attribution_counts, score={})
    for j, arm in enumerate(arms):
        delta = raw[:, j]-raw[:, 0]
        saved = meta['results'][arm]
        win = (raw[:, j] > 0).astype(int)-(raw[:, 0] > 0)
        attributed = sum(attribution_counts[arm].get(group, {}).get('total_team_delta', 0)
                         for group in groups)
        if (delta.mean() != saved['score_change']['mean_diff'] or raw[:, j].mean() != saved['mean']
                or delta.sum()*2 != attributed
                or (win > 0).sum() != saved['gained'] or (win < 0).sum() != saved['lost']):
            raise ValueError('Play score mismatch')
        report['score'][arm] = {name: statistics(delta[mask], resamples)
                                for name, mask in (('high', high), ('other', ~high)) if mask.sum() >= 2}
    return report


def compare(candidate, reference, resamples=3000):
    """Compare two scorers deal by deal after both have passed replay."""
    meta = []
    for folder in (candidate, reference):
        m = json.loads((folder/'summary.json').read_text())
        audit = json.loads((folder/'audit.json').read_text())
        if (audit['source'] != m['tables_sha256'] or audit['deals'] != m['count']
                or digest(folder/'tables.jsonl') != audit['source']):
            raise ValueError('Missing or stale replay for comparison')
        meta.append(m)
    a, b = meta
    fields = ('base', 'team', 'arms', 'groups', 'lineup', 'auction', 'external', 'width',
              'rule', 'offset', 'count', 'batch', 'device', 'precision', 'score')
    if any(a.get(k) != b.get(k) for k in fields) or list(a['arms']) != list(b['arms']):
        raise ValueError('Unmatched play trial settings')
    arms = [key for key in a['arms'] if key != 'base']
    sign = 1 if a['score'] == 'landlord_half' else -1
    scores = []
    with (candidate/'tables.jsonl').open() as left, (reference/'tables.jsonl').open() as right:
        for i, (x, y) in enumerate(zip(left, right, strict=True)):
            c, r = json.loads(x), json.loads(y)
            seed = DEV_BASE+a['offset']+i
            seat = c['base']['landlord']
            if (c['base'] != r['base'] or any(t['seed'] != seed or t['landlord'] != seat
                                             for row in (c, r) for t in row.values())):
                raise ValueError('Different seeds, baseline or landlord in paired comparison')
            scores.append([[sign*row[k]['reward'][seat]/2 for k in arms] for row in (c, r)])
    if len(scores) != a['count']:
        raise ValueError('Wrong paired trial length')
    raw = np.asarray(scores)
    result = {}
    for j, arm in enumerate(arms):
        delta = raw[:, 0, j]-raw[:, 1, j]
        win = (raw[:, 0, j] > 0).astype(int)-(raw[:, 1, j] > 0)
        result[arm] = dict(score_change=statistics(delta, resamples),
                           win_pp_change=statistics(100*win, resamples),
                           better=int((delta > 0).sum()), worse=int((delta < 0).sum()))
    return dict(candidate=a['pair'], reference=b['pair'], count=a['count'], score=a['score'],
                tables_sha256=[a['tables_sha256'], b['tables_sha256']], results=result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders', type=Path, nargs='+')
    p.add_argument('--resamples', type=int, default=2000)
    p.add_argument('--against', type=Path, help='Use existing audits to compare with this matched trial')
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    for folder in args.folders:
        if args.against:
            result = compare(folder, args.against, args.resamples)
            atomic_json(folder/'comparison.json', result)
            for arm, stats in result['results'].items():
                print(folder, arm, stats['score_change']['mean_diff'], stats['score_change']['ci95'])
            continue
        report = review(folder, args.resamples)
        atomic_json(folder/'audit.json', report)
        print(folder, report['tables'], 'verified', report['high'], 'high', flush=True)


if __name__ == '__main__':
    main()
