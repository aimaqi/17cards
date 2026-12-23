"""Screen a frozen team's existing development games for a new rocket planner.

Reuse the original action only while the two policies have exactly the same
mask and weights. Re-evaluate changed masks, replay from the first deviation,
and check every legal farmer continuation. This is a diagnostic, not a trial
for publishing a model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.audit_chain import allowed, check_changes
from ddz.cli.bench_landlord import public_rows
from ddz.cli.bench_pressure import initial_stake, report
from ddz.cli.combine_team import verify_unchanged
from ddz.cli.cooperation_data import play
from ddz.cli.review_cooperation import replay
from ddz.eval.assets import digest
from ddz.nn.closing import implementation_digest
from ddz.train.arena import greedy, load_policy
from ddz.train.champion import RULE, atomic_json


def verify_team(base, candidate):
    for model in (base, candidate):
        if (model.schema != 'ddz_team_v3' or not model.recapture or not model.certified_close
                or model.bomb_pair is not None or model.bomb_guard is not None or model.cover != 'off'):
            raise ValueError('Expected a frozen team without learned bomb overrides')
    if base.landlord_chain != 2 or candidate.landlord_chain not in (3, 4, 5, 6):
        raise ValueError('Expected a counterbomb reference and a rocket candidate')
    verify_unchanged(base, candidate, ())
    verify_unchanged(candidate, base, ())
    for name in ('landlord_pair', 'pair'):
        if getattr(getattr(base, name), 'width', None) != getattr(getattr(candidate, name), 'width', None):
            raise ValueError('Changed play width')


def changes(pool, rows, base, candidate):
    replay(pool, rows)
    b = pool.build_train_batch(False, 1, True)
    p, cards, slots = b['public'], b['cards'], b['episode_ids']
    active = p[:, 3].astype(bool) & p[:, 15].astype(bool) & (np.diff(b['offsets']) > 1)
    active &= cards[:, 0, 13:].all(1) | ((p[:, 37] > 0) & cards[:, 1, 13:].all(1))
    index = np.flatnonzero(active)
    if not len(index):
        return []
    part = public_rows(b, index)
    different = allowed(part, base.landlord_chain) != allowed(part, candidate.landlord_chain)
    index = index[np.logical_or.reduceat(different, part['offsets'][:-1])]
    if not len(index):
        return []
    starts = np.maximum.accumulate(np.where(np.r_[True, np.diff(slots) != 0], np.arange(len(slots)), 0))
    cases = [(int(slots[i]), int(i-starts[i])) for i in index]
    first = {}
    for lo in range(0, len(cases), 512):
        group = cases[lo:lo+512]
        specs = [_ddz_cpp.EpisodeSpec(i, rows[j]['seed'], RULE, [0]*3) for i, (j, _) in enumerate(group)]
        pool.reset_prefixes(specs, [rows[j]['picks'][:pos] for j, pos in group])
        obs, = pool.gather_batches(True, 16)
        if not np.array_equal(obs['slot_ids'], np.arange(len(group))):
            raise ValueError('Invalid first intervention')
        original = greedy(base, obs, 'cpu', False, False)
        new = greedy(candidate, obs, 'cpu', False, False)
        for (j, pos), old, pick in zip(group, original, new, strict=True):
            if j in first:
                continue
            if rows[j]['picks'][pos] != old:
                raise ValueError('Stored action differs from the re-evaluated reference')
            if pick != old:
                first[j] = rows[j]['picks'][:pos] + [int(pick)]
    if not first:
        return []
    seeds = [rows[j]['seed'] for j in first]
    new = play(pool, seeds, np.arange(len(first)), candidate, 'cpu', None, 'self', 'native',
               list(first.values()), compact=True)
    replay(pool, new)
    return [(a, rows[j]) for a, j in zip(new, first, strict=True)]


def screen(source, candidate_path, batch=256):
    meta = json.loads((source/'summary.json').read_text())
    table = source/'tables.jsonl'
    if meta['score'] != 'landlord' or digest(table) != meta['tables_sha256']:
        raise ValueError('Unverified pressure trial')
    name = next(iter(meta['policies']))
    ref = meta['policies'][name]
    base, _ = load_policy(Path(ref['path']), torch.device('cpu'), expected_sha256=ref['sha256'])
    candidate, info = load_policy(candidate_path, torch.device('cpu'))
    verify_team(base, candidate)
    pool = _ddz_cpp.EnvPool(4, 256, False)
    evidence, cases, records, seen = {}, [], [], set()
    leaves = 0
    with table.open() as stream:
        while True:
            block = [json.loads(line)[name] for _, line in zip(range(batch), stream)]
            if not block:
                break
            pairs = changes(pool, block, base, candidate)
            leaves += check_changes(pool, pairs, evidence, True, candidate.landlord_chain)
            updated = {a['seed']: a for a, _ in pairs}
            cases.extend(dict(before=b, after=a) for a, b in pairs)
            for row in block:
                if row['seed'] in seen or row['rule_id'] != RULE:
                    raise ValueError('Repeated deal or wrong rule')
                seen.add(row['seed'])
                records.append(dict(base=row, candidate=updated.get(row['seed'], row)))
    if len(records) != meta['count']:
        raise ValueError('Missing reference games')
    score = report(records, ['base', 'candidate'], 4000)
    high = [r for r in records if initial_stake(r['base']) >= 4]
    return dict(reference=ref['sha256'], source=meta['tables_sha256'], candidate=info['sha256'],
                rocket_sha256=implementation_digest(candidate.landlord_chain),
                mode=candidate.landlord_chain, deals=len(records), results=score,
                high_deals=len(high), high=report(high, ['base', 'candidate'], 4000) if len(high) >= 3 else None,
                verified_lines=leaves, changes=evidence, cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--policy', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    result = screen(args.source, args.policy)
    atomic_json(args.out, result)
    print(result['deals'], result['verified_lines'], result['changes'].get('all'))
    print(result['results']['candidate']['score_change'])


if __name__ == '__main__':
    main()
