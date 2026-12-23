"""Attribute the first landlord change and check every reply to certified finishes."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.arena import read_scores
from ddz.cli.audit_closing import ceiling
from ddz.cli.bench_pressure import initial_stake
from ddz.eval.assets import digest
from ddz.nn.closing import closing_moves, implementation_digest
from ddz.train.arena import load_policy, statistics
from ddz.train.champion import RULE, atomic_json


def allowed(b, mode=2):
    return closing_moves(b['cards'], b['public'], b['legal_rec'], b['offsets'],
                         recapture=True, landlord_chain=mode)


def explore(pool, pending, mode, batch=1024):
    """Check every allowed continuation against every legal reply on the actual deal."""
    leaves = 0
    while pending:
        chunk, pending = pending[-batch:], pending[:-batch]
        plan = [_ddz_cpp.EpisodeSpec(i, row[0], RULE, [0]*3) for i, row in enumerate(chunk)]
        pool.reset_prefixes(plan, [row[1] for row in chunk])
        for row in pool.episode_results(False, False):
            seed, _, seat, floor = chunk[row['episode_id']]
            if (row['seed'] != seed or row['landlord'] != seat or row['liveness_fault']
                    or row['reward'][seat] < floor):
                raise ValueError(f'Failed payout guarantee at {seed}')
            leaves += 1
        if pool.is_done():
            continue
        b, = pool.gather_batches(False, 1)
        mask = allowed(b, mode)
        for i, slot in enumerate(b['slot_ids']):
            seed, picks, seat, floor = chunk[slot]
            lo, hi = b['offsets'][i:i+2]
            moves = range(hi-lo)
            if seat == b['seats'][i]:
                if hi-lo > 1:
                    moves = np.flatnonzero(mask[lo:hi])
                if not len(moves):
                    raise ValueError(f'Broken landlord continuation at {seed}')
                if not b['legal_rec'][lo:hi, 15][list(moves)].all():
                    from ddz.nn.closing import can_wait
                    if mode < 5 or hi-lo == 1 or not can_wait(b['cards'][i], b['public'][i]):
                        raise ValueError(f'Unverified landlord pass at {seed}')
            for move in moves:
                pending.append((seed, picks+[int(move)], seat, floor))
    return leaves


def bomb_tags(before, after):
    """Classify the first changed response, keeping rocket swaps separate from quad swaps."""
    old, new = before[15], after[15]
    if old < 13 and new < 13:
        return ()
    if new == 0:
        return ('hold',)
    if old == 0:
        return ('take',)
    if old < 13 or new < 13:
        return ('ordinary_cover_to_bomb' if new >= 13 else 'bomb_to_ordinary_cover',)
    if new == 14:
        direction = 'use_rocket_first'
    elif old == 14:
        direction = 'save_rocket'
    else:
        direction = 'higher_quad' if after[16] > before[16] else 'lower_quad'
    return ('change_bomb', direction)


def check_changes(pool, changes, counts, require_proof, mode):
    if not changes:
        return 0
    pos = [next(i for i, (u, v) in enumerate(zip(a['picks'], b['picks'])) if u != v)
           for a, b in changes]
    plan = [_ddz_cpp.EpisodeSpec(i, a['seed'], RULE, [0]*3) for i, (a, _) in enumerate(changes)]
    pool.reset_prefixes(plan, [a['picks'][:j] for (a, _), j in zip(changes, pos, strict=True)])
    b, = pool.gather_batches(False, 1)
    pub, rec, off = b['public'], b['legal_rec'], b['offsets']
    if (not np.array_equal(b['slot_ids'], np.arange(len(pos)))
            or not (pub[:, 15] & pub[:, 3]).all()):
        raise ValueError('Changed the auction or farmer decisions')
    mask, floor = allowed(b, mode), ceiling(b['cards'], pub)
    pending = []
    for i, ((new, old), j) in enumerate(zip(changes, pos, strict=True)):
        ll = new['landlord']
        x, y = off[i]+new['picks'][j], off[i]+old['picks'][j]
        delta = new['reward'][ll]-old['reward'][ll]
        tags = ['all', 'response' if not pub[i, 22] else 'regain' if pub[i, 26] else 'opening']
        unit = ((1+int(pub[i, 41]))*(2+int(pub[i, 44])+int(pub[i, 47]))
                << int(pub[i, 35:38].sum()))
        if not pub[i, 22] and unit >= 8:
            tags.append('high_response')
        if rec[x, 15] >= 13 or rec[y, 15] >= 13:
            tags.append('bomb')
            if not pub[i, 22]:
                tags.extend(bomb_tags(rec[y], rec[x]))
                if (rec[off[i]:off[i+1], 15] >= 13).sum() >= 2:
                    tags.append('multiple_bombs')
        if mask[x] and (mode >= 3 or not mask[y]):
            tags.append('certified')
            if mode >= 3:
                if not (b['cards'][i, 0, 13:].all() or
                        (pub[i, 37] and b['cards'][i, 1, 13:].all())):
                    raise ValueError('Expected a landlord rocket decision')
                tags.append('rocket_played' if pub[i, 37] else 'rocket_held')
                if unit >= 8:
                    tags.append('high_exposure')
                if not rec[x, 15]:
                    tags.append('safe_wait')
                if (rec[x, 15] == 13 and not pub[i, 37]
                        and (b['cards'][i, 6, int(rec[x, 16])+1:13] == 4).any()):
                    tags.append('offer_quad')
                if rec[x, 15] == 14 and (b['cards'][i, 5, :13] == 4).any():
                    tags.append('rocket_over_quad')
            if new['reward'][ll] < floor[i]:
                raise ValueError('Deployed play missed a guaranteed finish')
            pending.append((new['seed'], new['picks'][:j+1], ll, int(floor[i])))
        elif require_proof:
            raise ValueError('Unexpected change without a proof')
        for tag in tags:
            counts.setdefault(tag, Counter()).update(
                deals=1, landlord_delta=delta, better=int(delta>0), worse=int(delta<0),
                gained=int(old['reward'][ll]<0<new['reward'][ll]),
                lost=int(new['reward'][ll]<0<old['reward'][ll]))
    return explore(pool, pending, mode)


def chain_mode(meta):
    actor, _ = load_policy(Path(meta['path']), torch.device('cpu'), expected_sha256=meta['sha256'])
    if not actor.landlord_chain:
        raise ValueError('Expected a landlord chain candidate')
    return int(actor.landlord_chain)


def check_planner(meta, mode, policies):
    if mode >= 3 and implementation_digest(mode) != meta.get('rocket_sha256'):
        # A match records the most advanced profile, which includes every
        # earlier rocket implementation. Verify that exact set of files.
        if implementation_digest(max(map(chain_mode, policies), default=mode)) != meta.get('rocket_sha256'):
            raise ValueError('Changed rocket planner')


def audit_pressure(folder, name, require_proof=True):
    """Check a preselected high-stakes match, one landlord table per policy."""
    meta = json.loads((folder/'summary.json').read_text())
    ref = next(iter(meta['policies']))
    if ref == name or name not in meta['policies'] or meta['score'] != 'landlord':
        raise ValueError('Expected a separate landlord candidate')
    if (digest(folder/'tables.jsonl') != meta['tables_sha256']
            or digest(folder/'deals.json') != meta['deals_sha256']):
        raise ValueError('Changed deals or tables')
    mode = chain_mode(meta['policies'][name])
    check_planner(meta, mode, meta['policies'].values())
    pool = _ddz_cpp.EnvPool(8, 128, False)
    deals = json.loads((folder/'deals.json').read_text())
    counts, pending, leaves = {}, [], 0
    if len(deals['chosen']) != meta['count']:
        raise ValueError('Missing selected deals')
    with (folder/'tables.jsonl').open() as f:
        for (seed, stake), line in zip(deals['chosen'], f, strict=True):
            rows = json.loads(line)
            a, b = rows[name], rows[ref]
            for row in (a, b):
                if (seed != row['seed'] or row['landlord'] != a['landlord']
                        or initial_stake(row) != stake or stake < deals['minimum']):
                    raise ValueError('Mismatched pressure deal')
            if a['picks'] != b['picks']:
                pending.append((a, b))
            if len(pending) == 1024:
                leaves += check_changes(pool, pending, counts, require_proof, mode)
                pending = []
    leaves += check_changes(pool, pending, counts, require_proof, mode)
    delta = counts.get('all', {}).get('landlord_delta', 0)
    if not np.isclose(delta/meta['count'], meta['results'][name]['score_change']['mean_diff']):
        raise ValueError('Landlord deltas do not explain pressure scores')
    return dict(source=meta['tables_sha256'], candidate=name, mode=mode,
                all_continuations=counts.get('certified', {}) == counts.get('all', {}),
                verified_lines=leaves, changes=counts)


def audit(folder, require_proof=True, resamples=5000):
    meta, diffs, _ = read_scores(folder)
    if meta['mode'] != 'free' or meta['rule']['rule_id'] != RULE:
        raise ValueError('Expected a paired classic free-bid match')
    mode = chain_mode(meta['A'])
    check_planner(meta, mode, (meta['A'], meta['B']))
    pool = _ddz_cpp.EnvPool(8, 128, False)
    pending, counts, high, wins = [], {}, [], []
    leaves = 0
    with (folder/'matches.jsonl').open() as f:
        for line in f:
            rows = json.loads(line)['tables']
            ll = rows[0]['landlord']
            a, b = rows[2*ll:2*ll+2]
            for row in rows:
                target = (a, b)[row['seat_policy'][ll]]
                if (row['landlord'] != ll or row['picks'] != target['picks']
                        or row['reward'] != target['reward']):
                    raise ValueError('Landlord-only attribution requires identical farmer responses')
            high.append(initial_stake(a) >= 4)
            wins.append(int(a['reward'][ll]>0)-int(b['reward'][ll]>0))
            if a['picks'] != b['picks']:
                pending.append((a, b))
            if len(pending) == 1024:
                leaves += check_changes(pool, pending, counts, require_proof, mode)
                pending = []
    if pending:
        leaves += check_changes(pool, pending, counts, require_proof, mode)
    x, mask = np.array(diffs), np.array(high)
    if not np.isclose(x.sum()*3, counts.get('all', {}).get('landlord_delta', 0)):
        raise ValueError('Landlord deltas do not explain match scores')
    groups = dict(high=mask, other=~mask)
    keep = np.ones(len(x), bool)
    keep[np.argmax(np.abs(x))] = False
    groups['without_largest'] = keep
    return dict(source=meta['matches_sha256'], mode=mode, verified_lines=leaves, changes=counts,
                all_continuations=counts.get('certified', {}) == counts.get('all', {}),
                win_pp=statistics(100*np.array(wins), resamples),
                score={key: dict(deals=int(which.sum()), **statistics(x[which], resamples))
                       for key, which in groups.items() if which.sum() >= 2})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--allow-learned', action='store_true')
    p.add_argument('--pressure', help='Candidate name in a bench_pressure report')
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    result = (audit_pressure(args.folder, args.pressure, not args.allow_learned) if args.pressure
              else audit(args.folder, not args.allow_learned))
    atomic_json(args.folder/'chain-audit.json', result)
    print(result['verified_lines'], result['changes'])


if __name__ == '__main__':
    main()
