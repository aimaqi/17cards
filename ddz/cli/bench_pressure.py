"""Select high-stake deals before the first play, then compare landlord strategies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.bench_landlord import paired_games, public_rows, summarize
from ddz.cli.combine_team import verify_unchanged
from ddz.cli.response_data import start_pool
from ddz.cli.review_cooperation import replay
from ddz.eval.assets import digest
from ddz.train.arena import DEV_BASE, greedy, load_policy, statistics
from ddz.train.champion import RULE, atomic_json


def initial_stake(row):
    """Undo in-play multipliers to verify the preselected auction after replay."""
    score = row['reward'][row['landlord']]
    return abs(score)/(2 << (row['bombs']+row['rockets']+int(row['spring'])))


def rocket_opportunities(cards):
    """Landlord holds rocket + quad and there may be a stronger outside quad."""
    own, unseen = cards[:, 0], cards[:, 6]
    # Only the landlord's observable joint unseen counts are used. Never
    # condition on the actual split or whether either farmer will bomb.
    lowest = np.where(own[:, :13] == 4, np.arange(13), 13).min(1)
    highest = np.where(unseen[:, :13] == 4, np.arange(13), -1).max(1)
    return own[:, 13:].all(1) & (highest > lowest)


def auction_stakes(pool, seeds, teacher, device, *, rocket=False):
    """Stop each table at the first landlord lead. No play or payout is inspected."""
    start_pool(pool, seeds)
    while True:
        b, = pool.gather_batches(True, 16)
        p = b['public']
        rows = np.flatnonzero(p[:, 3] == 0)
        if not len(rows):
            if (not (p[:, 15] & p[:, 22]).all() or p[:, 26:29].any()
                    or not np.array_equal(b['slot_ids'], np.arange(len(seeds)))):
                raise ValueError('Expected the landlord to open each deal')
            doubles = p[:, 41:48:3].astype(np.int64)+1
            stakes = ((doubles[:, 0]*doubles[:, 1:].sum(1)) << p[:, 35])/2
            if rocket:
                stakes[~rocket_opportunities(b['cards'])] = 0
            return stakes
        moves = greedy(teacher, public_rows(b, rows), device, False, False)
        pool.step_batches(b['slot_ids'][rows], b['seats'][rows], moves, np.zeros(len(rows), np.float32))


def select(pool, first, count, batch, teacher, device, minimum, limit, *, rocket=False):
    chosen = []
    for start in range(0, limit, batch):
        seeds = range(first+start, first+min(start+batch, limit))
        stakes = auction_stakes(pool, seeds, teacher, device, rocket=rocket)
        chosen.extend((seed, float(unit)) for seed, unit in zip(seeds, stakes, strict=True) if unit >= minimum)
        if len(chosen) >= count:
            return chosen[:count]
    raise ValueError('Not enough qualifying auctions in the requested range')


def compare(pool, chosen, actors, batch, device):
    names = list(actors)
    base = actors[names[0]]

    def choose(b):
        # Both farmers and all auction decisions are made by the reference.
        p = b['public']
        play = (p[:, 3] & p[:, 15]).astype(bool)
        strategy = np.where(play, b['slot_ids'] % len(names), 0)
        optional = np.diff(b['offsets']) > 1
        picks = np.zeros(len(play), np.int32)
        for j, name in enumerate(names):
            rows = np.flatnonzero(optional & (strategy == j))
            if len(rows):
                picks[rows] = greedy(actors[name] if j else base, public_rows(b, rows), device, False, False)
        return picks

    for lo in range(0, len(chosen), batch):
        group = chosen[lo:lo+batch]
        seeds = [s for s, _ in group]
        tables = paired_games(pool, seeds, names, choose)
        for (seed, stake), rows in zip(group, tables, strict=True):
            for row in rows.values():
                if initial_stake(row) != stake or row['seed'] != seed:
                    raise ValueError('The played deal differs from the selected auction')
            yield rows


def report(rows, names, resamples):
    scores = np.asarray([[r[k]['reward'][r[k]['landlord']] for k in names] for r in rows])
    result = summarize(scores, names, resamples)
    for j, name in enumerate(names):
        s = scores[:, j]
        delta = s-scores[:, 0]
        keep = np.ones(len(s), bool)
        keep[np.argmax(np.abs(delta))] = False
        result[name].update(losses_64=int((s <= -64).sum()), losses_128=int((s <= -128).sum()),
                            mean_loss=float(np.minimum(s, 0).mean()),
                            loss_change=statistics(np.minimum(s, 0)-np.minimum(scores[:, 0], 0), resamples),
                            without_largest=statistics(delta[keep], resamples))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teams', nargs='+', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=8192)
    p.add_argument('--min-stake', type=float, default=4.)
    p.add_argument('--rocket', action='store_true', help='Require rocket and a potentially beatable quad at opening')
    p.add_argument('--offset', type=int, required=True)
    p.add_argument('--limit', type=int, default=150000)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resamples', type=int, default=4000)
    args = p.parse_args(argv)
    if (args.count < 3 or args.batch < 1 or args.offset < 0 or args.offset+args.limit > 1 << 62
            or not 1 <= args.min_stake <= 32 or args.count > args.limit or args.resamples < 1
            or len(args.teams) < 2 or len(set(t.name for t in args.teams)) != len(args.teams)):
        p.error('Invalid stake, sample or teams')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    actors, meta = {}, {}
    for path in args.teams:
        actor, info = load_policy(path/'policy_latest.pt', device)
        if info['trained_rule'] != RULE or info['schema'] != 'ddz_team_v3' or actor.cover != 'off':
            raise ValueError('Expected classic calibrated teams')
        if actors:
            ref = next(iter(actors.values()))
            exclusions = ('landlord_pair.', 'landlord_margin', 'bomb_pair.', 'bomb_margin', 'bomb_guard.')
            verify_unchanged(ref, actor, exclusions)
            verify_unchanged(actor, ref, exclusions)
            if (actor.recapture, actor.certified_close) != (ref.recapture, ref.certified_close):
                raise ValueError('Changed farmer closing')
        actors[path.name], meta[path.name] = actor, info
    args.out.mkdir(parents=True, exist_ok=False)
    batch = args.batch
    pool = _ddz_cpp.EnvPool(8, (max(1024, len(actors)*batch)+7)//8, False)
    first = DEV_BASE+args.offset
    chosen = select(pool, first, args.count, 1024, next(iter(actors.values())), device,
                    args.min_stake, args.limit, rocket=args.rocket)
    atomic_json(args.out/'deals.json', dict(first=first, minimum=args.min_stake, rocket=args.rocket, chosen=chosen))
    print(len(chosen), 'qualifying deals from', chosen[-1][0]-first+1, 'auctions', flush=True)
    path = args.out/'tables.jsonl'
    rows, pending = [], []
    with path.open('x') as f:
        for r in compare(pool, chosen, actors, batch, device):
            rows.append(r)
            print(json.dumps(r, separators=(',', ':')), file=f)
            if len(rows) % (batch*4) == 0:
                print(len(rows), '/', args.count, flush=True)
    for row in rows:
        pending.extend(row.values())
        if len(pending) >= 1024:
            replay(pool, pending[:1024])
            pending = pending[1024:]
    if pending:
        replay(pool, pending)
    if len(rows) != args.count or any(digest(t/'policy_latest.pt') != meta[t.name]['sha256'] for t in args.teams):
        raise ValueError('Incomplete trial or changed policy')
    results = report(rows, list(actors), args.resamples)
    from ddz.nn.closing import implementation_digest
    atomic_json(args.out/'summary.json', dict(policies=meta, count=len(rows), device=str(device),
                rocket_sha256=implementation_digest(max(a.landlord_chain for a in actors.values())),
                tables=len(rows)*len(actors), tables_sha256=digest(path), deals_sha256=digest(args.out/'deals.json'),
                score='landlord', results=results))
    for name, result in results.items():
        change = result['score_change']
        print(name, change['mean_diff'], change['ci95'], result['losses_64'], result['losses_128'])


if __name__ == '__main__':
    main()
