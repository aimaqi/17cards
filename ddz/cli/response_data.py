"""Complete both sides of PASS vs cover on the original deal. No sampled hands."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.bench_landlord import public_rows
from ddz.cli.landlord_data import best
from ddz.env.types import ActorBatch, CSR
from ddz.eval.assets import digest
from ddz.train.arena import DEV_BASE, greedy, load_policy
from ddz.train.league import deal_seed


def eligible(public, offsets, rec):
    sizes = public[:, 23:26]
    total = sizes.sum(1)
    outside_solver = (total > 14) & ((sizes.min(1) > 4) | (total > 18))
    play = public[:, 3].astype(bool) & public[:, 15].astype(bool) & (public[:, 22] == 0)
    largest = np.maximum.reduceat(rec[:, 18], offsets[:-1])
    return play & outside_solver & (np.diff(offsets) > 1) & (largest < sizes[:, 0])


def start_pool(pool, seeds):
    pool.reset_generation([_ddz_cpp.EpisodeSpec(i, s, 'classic_rob_v1', [0]*3)
                           for i, s in enumerate(seeds)])
    if pool.active_count() != len(seeds):
        raise ValueError('Need one active slot per replay')


def results(pool, seeds):
    rows = sorted(pool.episode_results(), key=lambda r: r['episode_id'])
    for i, (row, seed) in enumerate(zip(rows, seeds, strict=True)):
        if (row['liveness_fault'] or row['episode_id'] != i or row['seed'] != seed
                or sum(row['reward']) or not all(row['reward'])):
            raise RuntimeError('Invalid replay settlement')
    return rows


@torch.inference_mode()
def original(pool, seeds, actor, device, farmers=None, with_history=False):
    start_pool(pool, seeds)
    positions = np.zeros(len(seeds), dtype=np.int32)
    chunks = []
    while not pool.is_done():
        b, = pool.gather_batches(True, 16)
        obs = ActorBatch(*(torch.from_numpy(b[k]).to(device) for k in ('cards','public','hist','mask')))
        legal = CSR(*(torch.from_numpy(b[k]).to(device) for k in ('legal_rec','offsets')))
        h = actor.encode(obs)
        logits = actor._play(h, obs, legal, None).float().cpu().numpy()
        if not np.isfinite(logits).all():
            raise FloatingPointError('Invalid actor score')
        off, rec, ids = b['offsets'], b['legal_rec'], b['slot_ids']
        picks = best(logits, off[:-1])
        rows = np.flatnonzero(eligible(b['public'], off, rec))
        if len(rows):
            if rec[off[rows], 15].any():
                raise RuntimeError('Expected PASS at the first legal index')
            scores = np.where(rec[:, 15] == 0, -np.inf, logits)
            covers = best(scores, off[:-1])[rows]
            if not covers.all():
                raise RuntimeError('Missing legal cover')
            slots = ids[rows]
            ix = off[rows]
            chunks.append(dict(slot=slots, pos=positions[slots], h=h[rows].half().cpu().numpy(),
                               cards=b['cards'][rows], public=b['public'][rows], move=rec[ix+covers],
                               cover=covers, gap=logits[ix+covers]-logits[ix]))
            if with_history:
                from ddz.nn.matchup import behavior
                chunks[-1]['behavior'] = behavior(b['hist'][rows], b['mask'][rows])
        if farmers is not None:
            farmer_actions(b, picks, farmers)
        np.add.at(positions, ids, 1)
        pool.step_batches(ids, b['seats'], picks, np.zeros(len(picks), np.float32))
    return results(pool, seeds), chunks


def farmer_actions(b, picks, farmers):
    pub = b['public']
    rows = np.flatnonzero(pub[:, 3].astype(bool) & (pub[:, 15] == 0) & (np.diff(b['offsets']) > 1))
    if len(rows):
        picks[rows] = farmers.choose(public_rows(b, rows))


def alternatives(pool, source, forks, actor, device, farmers=None):
    """Force each logged prefix including redeals and simultaneous doubles."""
    seeds = [source[s]['seed'] for s, _, _ in forks]
    start_pool(pool, seeds)
    # A simultaneous double has three choices in pending-seat order.
    end = np.array([p+1 for _, p, _ in forks])
    forced = np.zeros((len(forks), end.max()), np.int32)
    for i, (slot, pos, pick) in enumerate(forks):
        forced[i, :pos] = source[slot]['picks'][:pos]
        forced[i, pos] = pick
    cursor = np.zeros(len(forks), np.int32)
    while not pool.is_done():
        b, = pool.gather_batches(True, 16)
        ids = b['slot_ids']
        idx = cursor[ids]
        doubles = b['public'][:, 2].astype(bool)
        if doubles.any():
            if not (ids[doubles].reshape(-1, 3) == ids[doubles][::3, None]).all():
                raise RuntimeError('Unexpected ordering of doubles')
            idx[doubles] += np.arange(doubles.sum()) % 3
        picks = np.empty(len(ids), np.int32)
        fixed = idx < end[ids]
        picks[fixed] = forced[ids[fixed], idx[fixed]]
        free = np.flatnonzero(~fixed)
        if len(free):
            live = public_rows(b, free)
            choices = greedy(actor, live, device, False, False)
            if farmers is not None:
                farmer_actions(live, choices, farmers)
            picks[free] = choices
        np.add.at(cursor, ids, 1)
        pool.step_batches(ids, b['seats'], picks, np.zeros(len(ids), np.float32))
    return results(pool, seeds)


def paired_labels(base, other, pos, cover):
    if (base['seed'] != other['seed'] or base['landlord'] != other['landlord']
            or base['picks'][:pos] != other['picks'][:pos]
            or {base['picks'][pos], other['picks'][pos]} != {0, cover} or cover <= 0):
        raise ValueError('Unmatched response fork')
    column = base['landlord']
    rows = (other, base) if base['picks'][pos] else (base, other)
    return [r['reward'][column] for r in rows]


def collect(pool, seeds, actor, device, log, rng, farmers=None, with_history=False):
    source, chunks = original(pool, seeds, actor, device, farmers, with_history)
    if not chunks:
        return None
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    high = data['public'][:, 35:38].sum(1) >= 2
    # One ordinary decision per deal, up to four high-stakes decisions.
    keep = []
    for slot in np.unique(data['slot']):
        idx = np.flatnonzero(data['slot'] == slot)
        for group, limit in ((idx[high[idx]], 4), (idx[~high[idx]], 1)):
            keep.extend(rng.permutation(group)[:limit])
    data = {k: x[keep] for k, x in data.items()}
    forks = []
    for s, pos, cover in zip(data.pop('slot'), data['pos'], data['cover']):
        prior = source[s]['picks'][pos]
        forks.append((int(s), int(pos), 0 if prior else int(cover)))
    labels, codes = [], []
    for start in range(0, len(forks), len(seeds)):
        part = forks[start:start+len(seeds)]
        for (slot, pos, _), alt in zip(part, alternatives(pool, source, part, actor, device, farmers), strict=True):
            base = source[slot]
            cover = int(data['cover'][len(labels)])
            labels.append(paired_labels(base, alt, pos, cover))
            codes.append(base['seed'])
            print(json.dumps(dict(pos=pos, cover=cover, base=base, alternative=alt),
                             separators=(',', ':')), file=log)
    return dict(seed=torch.from_numpy(np.asarray(codes, dtype=np.uint64)), payout=torch.tensor(labels),
                **{k: torch.from_numpy(v) for k, v in data.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--batch', type=int, default=768)
    p.add_argument('--shards', type=int, default=48)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--evaluation', action='store_true', help='Use the development range, never fit on it')
    args = p.parse_args()
    count = args.batch*args.shards
    if min(args.batch, args.shards) < 1 or args.offset < 0 or args.offset+count > 1 << 48:
        p.error('Invalid collection bounds')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    actor, meta = load_policy(args.policy, device)
    if meta['schema'] != 'ddz_team_v1' or meta['trained_rule'] != 'classic_rob_v1':
        p.error('Requires the classic P4 team')
    args.out.mkdir(parents=True, exist_ok=False)
    pool = _ddz_cpp.EnvPool(8, (args.batch+7)//8, False)
    info = dict(policy=meta, offset=args.offset, batch=args.batch, evaluation=args.evaluation, shards=[])
    for i in range(args.shards):
        start = args.offset+i*args.batch
        seeds = [DEV_BASE+s if args.evaluation else deal_seed(4242, (1 << 54)+s)
                 for s in range(start, start+args.batch)]
        log = args.out/f'{i:04}.jsonl'
        with log.open('x') as f:
            data = collect(pool, seeds, actor, device, f, np.random.default_rng([572, start]))
        if data is None:
            raise ValueError('No eligible decisions in shard')
        path = log.with_suffix('.pt')
        torch.save(data, path)
        high = int((data['public'][:, 35:38].sum(1) >= 2).sum())
        info['shards'].append(dict(rows=len(data['seed']), high=high, sha256=digest(path), log=digest(log)))
        print(i+1, len(data['seed']), high, flush=True)
    (args.out/'manifest.json').write_text(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
