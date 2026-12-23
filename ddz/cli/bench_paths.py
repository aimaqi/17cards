"""Evaluate one P4-3 landlord decision per deal against frozen three-seat continuations."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ddz.cli.bench_focus import paired_gaps
from ddz.cli.bench_search import finish, positions, traces
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.endgame import should_use_endgame
from ddz.search.landlord import BOMBS, high_stakes, phase_name
from ddz.search.watchdog import TimedSearch
from ddz.train.arena import load_policy, statistics

GROUPS = ('opening', 'lead', 'response', 'bomb', 'high')


def choose(rows, per_group, groups=GROUPS):
    """Fix the next stratum before looking at the deal. Never filter on outcome."""
    taken = 0
    for row in rows:
        target = groups[taken % len(groups)]
        eligible = []
        for pos, view, legal in positions(row):
            if not view.public[15] or should_use_endgame(view):
                continue
            tags = {phase_name(view)}
            if 'opening' in tags and len(legal) <= 20:
                tags.remove('opening')
            if high_stakes(view):
                tags.add('high')
            if not view.public[22] and any(a.kind in BOMBS for a in legal):
                tags.add('bomb')
            if target in tags:
                eligible.append((pos, view, legal))
        if eligible:
            pos, view, legal = eligible[np.random.default_rng([31, taken]).integers(len(eligible))]
            yield target, row['seed'], row['picks'][:pos], view, legal
            taken += 1
            if taken == per_group * len(groups):
                return
    raise ValueError('Insufficient eligible development deals')


def evaluate(case, worker, pure, index):
    group, seed, prefix, view, legal = case
    prior = pure.analyze(view, legal).action
    d = worker.analyze(view, legal, rng=np.random.default_rng([43, index]))
    if worker.error or d.mode == 'fallback_env' or d.action not in legal:
        raise RuntimeError(worker.error or 'No valid policy decision')
    if d.switched_from_prior != (d.action != prior) or (d.screening and d.screening[0].action != prior):
        raise RuntimeError('Mismatched baseline')
    diff = independent = win_delta = 0
    scores = None
    if d.switched_from_prior:
        moves = [prior, d.action]
        scores = [finish(seed, prefix, a, pure) for a in moves]
        diff = scores[1] - scores[0]
        win_delta = int(scores[1] > 0) - int(scores[0] > 0)
        independent = float(paired_gaps(view, legal, moves, pure, worker.profile, index,
                                        batches=1).mean())

    def describe(c):
        return dict(action=c.action.key, mean=c.mean_score, margin=c.j_score)

    return dict(group=group, seed=seed, prefix=prefix, phase=phase_name(view),
                multiplier=2**int(view.public[35:38].sum()), legal=len(legal),
                mode=d.mode, ms=d.elapsed_ms, worlds=d.worlds_completed, risk_penalty=d.risk_penalty,
                screen=[describe(c) for c in d.screening],
                confirm=[describe(c) for c in d.candidates] if d.batches_completed == 2 else [],
                prior=prior.key, action=d.action.key, changed=d.switched_from_prior,
                scores=scores, diff=diff, win_delta=win_delta, independent=independent)


def summarize(rows):
    return dict(count=len(rows), switches=sum(r['changed'] for r in rows),
                confirmed=sum(bool(r['confirm']) for r in rows),
                fallbacks=sum(r['mode'].startswith('fallback') for r in rows),
                ms_p50_p95_max=np.percentile([r['ms'] for r in rows], [50, 95, 100]).tolist(),
                win_delta=sum(r['win_delta'] for r in rows),
                replay=statistics([r['diff'] for r in rows], 4000),
                independent=statistics([r['independent'] for r in rows], 4000))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--per-group', type=int, default=32)
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=GROUPS)
    parser.add_argument('--offset', type=int, default=150_000_000)
    args = parser.parse_args(argv)
    if len(set(args.groups)) != len(args.groups):
        parser.error('Duplicate groups')
    if args.per_group < 2:
        parser.error('Need at least two deals per group')
    torch.set_num_threads(1)
    actor, meta = load_policy(args.policy, torch.device('cpu'))
    profile = load_search_profile('landlord3')
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with TimedSearch(actor, profile, args.device) as worker:
        evaluator, other = load_policy(args.policy, torch.device(args.device))
        if meta != other:
            raise RuntimeError('Policy changed during load')
        pure = SearchPolicy(evaluator, load_search_profile('none'), device=args.device)
        games = traces(evaluator, pure.device, args.offset, max(512, args.per_group * 80))
        with (args.out/'cases.jsonl').open('x') as f:
            for i, case in enumerate(choose(games, args.per_group, args.groups)):
                row = evaluate(case, worker, pure, i)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if len(rows) % 20 == 0:
                    print(len(rows), 'positions', flush=True)
    stats = {g: summarize([r for r in rows if r['group'] == g]) for g in args.groups}
    stats['all'] = summarize(rows)
    data = dict(policy=meta, device=args.device, torch=str(torch.__version__), offset=args.offset,
                groups=args.groups, profile=asdict(profile), stats=stats)
    (args.out/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    print(stats['all'])


if __name__ == '__main__':
    main()
