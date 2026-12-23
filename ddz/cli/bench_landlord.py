"""Duplicate deals with one or more landlord decision stages replaced."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.train.arena import DEV_BASE, greedy, load_policy, statistics

# A cleared trick has no table owner. Counts are rotated to the observer.
ARMS = {'base': 0, 'opening': 1, 'lead': 2, 'response': 4, 'all': 7}
FOCUS = {**ARMS, 'defense': 8, 'high': 16}
OMIT = {'all': 7, 'without_opening': 6, 'without_lead': 5, 'without_response': 3}
RULE = 'classic_rob_v1'


def stage_bits(public):
    play = (public[:, 3] == 1) & (public[:, 15] == 1)
    return np.where(play, np.where(public[:, 22], np.where(public[:, 26], 2, 1), 4), 0)


def intervention_bits(public):
    stage = stage_bits(public)
    defense = public[:, 24:26].min(1) <= 2
    high = public[:, 35:38].sum(1) >= 2
    return np.where(stage != 0, stage | (8*defense) | (16*high), 0)


def public_rows(b, rows):
    """Do not send unused seats or evaluator routing data to an external player."""
    off = b['offsets']
    sizes = np.diff(off)[rows]
    local = np.r_[0, sizes.cumsum()]
    idx = np.arange(local[-1]) + np.repeat(off[rows]-local[:-1], sizes)
    inputs = {k:b[k][rows] for k in ('cards','public','hist','mask')}
    return dict(**inputs, offsets=local, legal_rec=b['legal_rec'][idx])


def play(pool, seeds, base, candidate, farmers, device, arms, auction):
    """One active slot per table, no slot refills. Routing uses only relative public features."""
    masks = FOCUS | OMIT
    bits = np.array([masks[name] for name in arms])

    def select(b):
        stage = intervention_bits(b['public'])
        picks = greedy(base, b, device, False, auction == 'fixed')
        farmer = (b['public'][:, 3] == 1) & (stage == 0)
        use = (bits[b['slot_ids'] % len(arms)] & stage) != 0
        if farmers is candidate:
            use |= farmer
        elif farmers is not base:
            rows = np.flatnonzero(farmer & (np.diff(b['offsets']) > 1))
            if len(rows):
                picks[rows] = farmers.choose(public_rows(b, rows))
        if use.any() and candidate is not base:
            if hasattr(candidate, 'choose'):
                rows = np.flatnonzero(use)
                picks[rows] = candidate.choose(public_rows(b, rows))
            else:
                picks[use] = greedy(candidate, b, device, False, False)[use]
        return picks

    yield from paired_games(pool, seeds, arms, select)


def paired_games(pool, seeds, arms, select):
    n = len(arms)
    plan = [_ddz_cpp.EpisodeSpec(i*n+j, seed, RULE, [0]*3)
            for i, seed in enumerate(seeds) for j in range(n)]
    pool.reset_generation(plan)
    if pool.active_count() != len(plan):
        raise ValueError('One concurrent slot required per table')
    while not pool.is_done():
        b, = pool.gather_batches(True, 16)
        picks = select(b)
        pool.step_batches(b['slot_ids'], b['seats'], picks, np.zeros(len(picks), np.float32))
    rows = sorted(pool.episode_results(), key=lambda r: r['episode_id'])
    if len(rows) != len(plan):
        raise RuntimeError('Missing tables')
    for i, r in enumerate(rows):
        if (r['liveness_fault'] or r['episode_id'] != i or r['seed'] != seeds[i//n]
                or sum(r['reward']) or not all(r['reward'])):
            raise RuntimeError('Invalid match')
    for i in range(0, len(rows), n):
        cluster = dict(zip(arms, rows[i:i+n], strict=True))
        if len({(r['landlord'],r['redeals'],r['robs']) for r in cluster.values()}) != 1:
            raise RuntimeError('Mismatched auction')
        yield cluster


def summarize(scores, arms, resamples):
    scores = np.asarray(scores)
    out = {}
    for j, arm in enumerate(arms):
        s = scores[:, j]
        delta = s - scores[:, 0]
        win = (s > 0).astype(int)
        change = win - (scores[:, 0] > 0)
        out[arm] = dict(mean=float(s.mean()), win_rate=float(win.mean()),
                        gained=int((change > 0).sum()), lost=int((change < 0).sum()),
                        score_change=statistics(delta, resamples),
                        win_pp_change=statistics(100*change, resamples))
    return out


def compare_landlords(root, folder, a, b, candidate, opponent, auction, offset, seeds):
    """P4-2 promotion uses duplicate landlord scores with the same frozen farmers."""
    main(['--policy', str(b), '--challenger', str(a), '--auction', auction, '--only-all',
          '--offset', str(offset), '--count', str(seeds), '--batch', '512', '--out', str(folder)])
    meta = json.loads((folder/'summary.json').read_text())
    if (meta['base']['sha256'] != opponent['policy'] or meta['candidate']['sha256'] != candidate['policy']
            or meta['farmers'] != meta['base'] or meta['count'] != seeds or meta['offset'] != offset
            or meta['auction'] != auction or digest(folder/'tables.jsonl') != meta['tables_sha256']):
        raise ValueError('Landlord trial inputs changed')
    result = meta['results']['all']
    score = result['score_change']
    return dict(mean_diff=score['mean_diff'], ci95=score['ci95'], auction=auction, seeds=seeds,
                win_pp=result['win_pp_change']['mean_diff'], offset=offset,
                folder=str(folder.relative_to(root.resolve())), matches_sha256=meta['tables_sha256'],
                high=meta['high_opening'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--challenger', required=True, help='Local policy path or douzero-adp/douzero-wp')
    p.add_argument('--farmers', choices=['base','douzero-adp','douzero-wp','perfectdou'], default='base')
    p.add_argument('--auction', choices=['fixed','native'], default='fixed')
    p.add_argument('--offset', type=int, required=True)
    p.add_argument('--count', type=int, default=4096)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--resamples', type=int, default=2000)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--only-all', action='store_true')
    group.add_argument('--focus', action='store_true', help='Include short-farmer and high-stakes interventions')
    group.add_argument('--omit-each', action='store_true',
                       help='Compare reverting each individual stage against the full candidate')
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if (args.count < 2 or args.offset < 0 or args.offset + args.count > 2**62
            or min(args.batch,args.resamples) < 1):
        p.error('Invalid development range or batch settings')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    base, source = load_policy(args.policy, device)
    arms = ['base','all'] if args.only_all else list(OMIT if args.omit_each else ARMS)
    if args.focus:
        arms = list(FOCUS)
    pool = _ddz_cpp.EnvPool(8, (len(arms)*args.batch+7)//8, False)
    scores = []
    high = []
    with ExitStack() as stack:
        if args.challenger in ('douzero-adp','douzero-wp'):
            candidate = DouZero(args.challenger, device)
            challenger = candidate.meta
        else:
            candidate, challenger = load_policy(Path(args.challenger), device)
        if args.farmers == 'base':
            farmers = base
        elif args.farmers == 'perfectdou':
            from ddz.eval.perfect import PerfectDou
            farmers = PerfectDou(8)
            stack.callback(farmers.close)
        elif args.farmers == args.challenger:
            farmers = candidate
        else:
            farmers = DouZero(args.farmers, device)
        args.out.mkdir(parents=True, exist_ok=False)
        path = args.out/'tables.jsonl'
        with path.open('x') as f:
            for start in range(0, args.count, args.batch):
                first = DEV_BASE + args.offset + start
                seeds = range(first, first + min(args.batch, args.count-start))
                for tables in play(pool, seeds, base, candidate, farmers, device, arms, args.auction):
                    scores.append([r['reward'][r['landlord']] for r in tables.values()])
                    # Group by the multiplier already visible at opening, before either
                    # landlord can influence the result by bombing or earning a spring.
                    if tables[arms[0]]['robs'] >= 2:
                        high.append(scores[-1])
                    print(json.dumps(tables, separators=(',',':')), file=f)
                if start % (4*args.batch) == 0:
                    print(len(scores), '/', args.count, flush=True)
    stats = summarize(scores, arms, args.resamples)
    high_stats = dict(count=len(high))
    if len(high) >= 2:
        values = np.asarray(high)
        high_stats['by_arm'] = {arm: statistics(values[:, j] - values[:, 0], args.resamples)
                                for j, arm in enumerate(arms[1:], 1)}
        if 'all' in high_stats['by_arm']:
            high_stats.update(high_stats['by_arm']['all'])
    report = dict(high_opening=high_stats, base=source, candidate=challenger, farmers=source if farmers is base else farmers.meta,
                  rule=RULE, auction=args.auction, device=args.device, precision='fp32', batch=args.batch,
                  offset=args.offset, count=args.count, tables=len(arms)*len(scores),
                  reference_arm=arms[0], results=stats, tables_sha256=digest(path))
    (args.out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    for k, r in stats.items():
        print(k, 'score', round(r['mean'],4), 'delta', round(r['score_change']['mean_diff'],4),
              'win pp', round(r['win_pp_change']['mean_diff'],3), flush=True)


if __name__ == '__main__':
    main()
