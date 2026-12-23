"""Replay the grouped farmer trials, independently reconstructing trick ownership."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from ddz import _ddz_cpp
from ddz.cli.bench_farmers import SEATS, OMIT, RULE
from ddz.eval.assets import digest
from ddz.nn.farmers import GROUPS
from ddz.train.arena import DEV_BASE


def inspect(row, counts):
    table = _ddz_cpp.Table()
    table.reset(row['seed'], RULE)
    landlord = row['landlord']
    trace, events = [], []
    owner = None
    passes = 0
    while True:
        moves = {}
        for seat in table.pending():
            legal = table.legal(seat)
            idx = row['picks'][len(trace)]
            if not 0 <= idx < len(legal):
                raise ValueError('Invalid pick')
            rec = legal[idx].tobytes()
            moves[seat] = rec
            group = None
            n = rec[18]
            if rec[15] <= 14:
                rel = (seat-landlord)%3
                if rel != len(events)%3:
                    raise ValueError('Wrong play order')
                if rel:
                    group = 3*(rel-1) + (0 if owner is None else 1 if owner == landlord else 2)
                    if len(legal)>1:
                        key = GROUPS[group]
                        counts[key] += 1
                        counts[key+'_passes'] += int(not n)
                        counts[key+'_cards'] += n
                        counts[key+'_bombs'] += int(rec[15] in (13,14))
                events.append(n)
                if n:
                    owner = seat
                    passes = 0
                else:
                    passes += 1
                    if passes == 2:
                        owner = None
            trace.append((group,n))
        result = table.step(moves)
        if result.done or result.liveness_fault:
            break
    if (result.liveness_fault or len(trace) != len(row['picks']) or table.landlord() != landlord
            or list(result.reward) != row['reward'] or result.spring != row['spring']
            or (table.robs(),table.bombs(),table.rockets()) != (row['robs'],row['bombs'],row['rockets'])):
        raise ValueError('Replay mismatch')
    counts['finish_'+('landlord','down','up')[(len(events)-1)%3]] += 1
    # Only nonterminal plays can win the next lead. Do not credit forced passes.
    for i,(group,n) in enumerate(trace[:-1]):
        if group is not None and n:
            key = GROUPS[group]
            counts[key+'_plays'] += 1
            counts[key+'_kept'] += int(i+2 < len(trace) and not (trace[i+1][1] or trace[i+2][1]))
    return trace


def audit(folder):
    meta = json.loads((folder/'summary.json').read_text())
    path = folder/'tables.jsonl'
    masks = meta['masks']
    if (digest(path) != meta['tables_sha256'] or masks not in (SEATS,OMIT)
            or list(GROUPS) != meta['groups'] or meta['reference_arm'] != next(iter(masks))):
        raise ValueError('Invalid protocol or file hash')
    ref = meta['reference_arm']
    out = {arm:Counter() for arm in masks}
    with path.open() as f:
        for i,line in enumerate(f):
            cluster = json.loads(line)
            if list(cluster) != list(masks):
                raise ValueError('Wrong lineup')
            control = cluster[ref]
            for arm,row in cluster.items():
                if (row['seed'] != DEV_BASE+meta['offset']+i or row['rule_id'] != RULE
                        or row['landlord'] != control['landlord'] or row['redeals'] != control['redeals']):
                    raise ValueError('Wrong deal')
                c = out[arm]
                trace = inspect(row,c)
                c['tables'] += 1
                score = -row['reward'][row['landlord']]
                c['wins'] += int(score > 0)
                c['score'] += score
                if arm == ref:
                    baseline = trace
                    continue
                if row['picks'] == control['picks']:
                    continue
                j = next(j for j,(a,b) in enumerate(zip(row['picks'],control['picks'])) if a != b)
                group,n = trace[j]
                g,b = baseline[j]
                if group is None or group != g:
                    raise ValueError('Unrelated first divergence')
                if arm in ('old_give','old_take'):
                    if group%3 != 2 or (bool(n),bool(b)) != (arm=='old_give',arm=='old_take'):
                        raise ValueError('Wrong pass direction')
                elif not (masks[ref]^masks[arm]) & (1 << group):
                    raise ValueError('Wrong farmer stage')
                c['changed'] += 1
    for k,c in out.items():
        r = meta['results'][k]
        if (c['tables'] != meta['count'] or c['score']/meta['count'] != r['mean']
                or c['wins']/meta['count'] != r['win_rate']):
            raise ValueError('Score mismatch')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+')
    for path in parser.parse_args(argv).folders:
        data = audit(path)
        (path/'audit.json').write_text(json.dumps(data,indent=2))
        print(path, sum(d['tables'] for d in data.values()), 'tables verified', flush=True)


if __name__ == '__main__':
    main()
