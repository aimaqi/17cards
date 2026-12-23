"""Replay the stage ablations and measure changes in trick control."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from ddz import _ddz_cpp
from ddz.cli.bench_landlord import RULE
from ddz.eval.assets import digest
from ddz.train.arena import DEV_BASE


def inspect(row, counts, contexts=None):
    table = _ddz_cpp.Table()
    table.reset(row['seed'], RULE)
    landlord = row['landlord']
    choices = row['picks']
    pos = 0
    events = []
    phases = []
    while True:
        moves = {}
        for seat in table.pending():
            legal = table.legal(seat)
            if not 0 <= choices[pos] < len(legal):
                raise ValueError('Invalid action')
            rec = legal[choices[pos]].tobytes()
            moves[seat] = rec
            phase = None
            context = set()
            if rec[15] <= 14:
                if seat == landlord:
                    if not events:
                        phase = 'opening'
                    elif events[-1] == events[-2] == 0:
                        phase = 'lead'
                    else:
                        phase = 'response'
                    context.add(phase)
                    if min(table.hand_size((seat+i)%3) for i in (1,2)) <= 2:
                        context.add('defense')
                    if table.robs() + table.bombs() + table.rockets() >= 2:
                        context.add('high')
                    if phase == 'opening':
                        hand = table.hand_of(seat)
                        for size in (2, 3, 4):
                            counts[f'opening_split_{size}'] += int(any(
                                0 < rec[j] < size and hand[j] == size for j in range(13)))
                        counts['opening_split_rocket'] += int(hand[13] and hand[14] and rec[13] != rec[14])
                    if len(legal) > 1:
                        counts[phase] += 1
                        counts[phase+'_cards'] += rec[18]
                        counts[phase+'_passes'] += int(not rec[18])
                        counts[phase+'_bombs'] += int(rec[15] in (13,14))
                        if phase != 'response':
                            counts[phase+'_singles'] += int(rec[15] == 1)
                events.append(rec[18])
            phases.append(phase)
            if contexts is not None:
                contexts.append(context)
            pos += 1
        result = table.step(moves)
        if result.done or result.liveness_fault:
            break
    if (result.liveness_fault or pos != len(choices) or table.landlord() != landlord
            or list(result.reward) != row['reward'] or result.spring != row['spring']
            or (table.robs(),table.bombs(),table.rockets()) != (row['robs'],row['bombs'],row['rockets'])):
        raise ValueError('Table replay failed')
    # Count only non-terminal landlord plays. A new lead requires both farmers to pass.
    for i in range(0,len(events)-1,3):
        if not events[i]:
            continue
        stage = 'opening' if not i else 'lead' if events[i-2:i] == [0,0] else 'response'
        counts[stage+'_plays'] += 1
        counts[stage+'_kept'] += int(events[i+1:i+3] == [0,0])
    return phases


def audit(folder):
    meta = json.loads((folder/'summary.json').read_text())
    path = folder/'tables.jsonl'
    if digest(path) != meta['tables_sha256']:
        raise ValueError('Incorrect table hash')
    data = {k:Counter() for k in meta['results']}
    total = 0
    with path.open() as f:
        for i,line in enumerate(f):
            cluster = json.loads(line)
            if set(cluster) != set(data):
                raise ValueError('Missing arm')
            base = cluster[meta.get('reference_arm','base')]
            for name,row in cluster.items():
                if (row['seed'] != DEV_BASE+meta['offset']+i or row['rule_id'] != RULE
                        or row['landlord'] != base['landlord'] or row['redeals'] != base['redeals']):
                    raise ValueError('Mismatched deals')
                counts = data[name]
                contexts = []
                inspect(row, counts, contexts)
                reward = row['reward'][row['landlord']]
                counts['sum'] += reward
                counts['wins'] += int(reward>0)
                counts['tables'] += 1
                total += 1
                # Partition by the auction only. The first divergent action is
                # a diagnostic label, not a causal attribution of the full return.
                bucket = 'high_start' if base['robs'] >= 2 else 'low_start'
                delta = reward - base['reward'][base['landlord']]
                counts[bucket + '_tables'] += 1
                counts[bucket + '_delta'] += delta
                if row['picks'] == base['picks']:
                    continue
                idx = next(k for k,(a,b) in enumerate(zip(row['picks'],base['picks'])) if a!=b)
                if not contexts[idx] or name.removeprefix('without_') not in contexts[idx] | {'all'}:
                    raise ValueError('First divergence outside the selected landlord stage')
                counts['changed'] += 1
                for context in contexts[idx]:
                    key = f'{bucket}_first_{context}'
                    counts[key] += 1
                    counts[key + '_delta'] += delta
    for name,counts in data.items():
        result = meta['results'][name]
        if (counts['tables'] != meta['count'] or counts['sum']/meta['count'] != result['mean']
                or counts['wins']/meta['count'] != result['win_rate']):
            raise ValueError('Score mismatch')
        for bucket in ('high_start', 'low_start'):
            attributed = sum(counts[f'{bucket}_first_{stage}_delta']
                             for stage in ('opening', 'lead', 'response'))
            if attributed != counts[bucket + '_delta']:
                raise ValueError('Incomplete landlord divergence accounting')
    if total != meta['tables']:
        raise ValueError('Missing cluster')
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',type=Path,nargs='+')
    for path in p.parse_args(argv).folders:
        data = audit(path)
        (path/'audit.json').write_text(json.dumps(data,indent=2))
        print(path, sum(d['tables'] for d in data.values()), 'tables verified', flush=True)


if __name__ == '__main__':
    main()
