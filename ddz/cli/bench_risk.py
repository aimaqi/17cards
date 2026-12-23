"""Head-to-head high-stakes replay and payout calibration on the same public decisions."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ddz.cli.bench_search import finish, positions, traces
from ddz.eval.assets import digest
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.defense import big_joker, gap_scale
from ddz.search.endgame import should_use_endgame
from ddz.search.landlord import high_stakes, phase_name
from ddz.search.watchdog import TimedSearch
from ddz.train.arena import load_policy, statistics

GROUPS = ('lead', 'opening', 'response')


def matches(view, actions, target):
    if target in GROUPS:
        return phase_name(view) == target
    if phase_name(view) != 'response':
        return False
    if target == 'short':
        return 2 in view.public[24:26]
    return target == 'joker' and any(map(big_joker, actions)) and np.any(view.cards[6, :13] == 4)


def choose(games, per_group, groups=GROUPS):
    """One root per deal. Select the next group before seeing any outcome."""
    n = 0
    for row in games:
        target = groups[n % len(groups)]
        # An impossibility shortcut only. No position from such a game can qualify.
        if row['robs'] + row['bombs'] + row['rockets'] < 2:
            continue
        roots = [(pos, v, moves) for pos, v, moves in positions(row)
                 if v.public[15] and high_stakes(v) and matches(v, moves, target)
                 and not should_use_endgame(v)]
        if not roots:
            continue
        pos, view, legal = roots[np.random.default_rng([71, n]).integers(len(roots))]
        yield row['seed'], row['picks'][:pos], view, legal
        n += 1
        if n == len(groups)*per_group:
            return
    raise ValueError('Insufficient high-multiplier games')


def evaluate(case, engines, pure, index):
    seed, prefix, view, legal = case
    prior = pure.analyze(view, legal)
    # Fix two actions independently of either search's scores or hidden deal.
    moves = [c.action for c in prior.candidates[:2]]
    results = {}
    for name in (reversed(engines) if index % 2 else engines):
        worker = engines[name]
        d = worker.analyze(view, legal, rng=np.random.default_rng([442, index]))
        if worker.error or d.mode != 'landlord_paths' or d.screening[0].action != prior.action:
            raise RuntimeError(worker.error or f'Incomplete or mismatched screening {name} {d.mode}')
        by_move = {c.action: c for c in d.screening}
        second = by_move[moves[1]]
        scale = gap_scale(second.mean_diff, second.std_diff, worker.profile.response_gap_scale)
        if phase_name(view) != 'response':
            scale = 1.
        results[name] = dict(defense=asdict(d.defense_report) if d.defense_report else None,
                             gap_scale=scale, styles=asdict(d.style_report) if d.style_report else None,
                             chosen=legal.index(d.action), predicted=[by_move[a].mean_score for a in moves],
                             ms=d.elapsed_ms, confirmed=d.batches_completed == 2, kept=d.kept_rates,
                             stress=d.stress_gain, risk=d.risk_penalty, control=d.control_penalty)
    # Only the adjudicator sees the real deal. All continuations use the same weights.
    actual = {legal.index(a): finish(seed, prefix, a, pure) for a in moves}
    pair = list(actual.values())
    for item in results.values():
        idx = item['chosen']
        if idx not in actual:
            actual[idx] = finish(seed, prefix, legal[idx], pure)
        item['diff'] = actual[idx] - pair[0]
        item['win'] = int(actual[idx] > 0) - int(pair[0] > 0)
        errors = np.subtract(item['predicted'], pair)
        item['mae'] = float(np.abs(errors).mean())
        item['raw_gap_error'] = float(abs(errors[1] - errors[0]))
        a, b = item['predicted']
        item['gap_error'] = abs(item['gap_scale']*(b-a) - (pair[1]-pair[0]))
    return dict(seed=seed, prefix=prefix, group=phase_name(view), actions=[legal.index(a) for a in moves],
                multiplier=2**int(view.public[35:38].sum()), actual=pair, **results)


def summarize(rows, profiles=('landlord3', 'landlord4')):
    out = dict(count=len(rows))
    for name in profiles:
        items = [r[name] for r in rows]
        out[name] = dict(mean_absolute_error=float(np.mean([r['mae'] for r in items])),
                         raw_gap_error=float(np.mean([r['raw_gap_error'] for r in items])),
                         gap_rmse=float(np.sqrt(np.mean([r['gap_error']**2 for r in items]))),
                         defense_checks=sum(bool(r.get('defense')) for r in items),
                         gap_error=float(np.mean([r['gap_error'] for r in items])),
                         switches=sum(r[name]['chosen'] != r['actions'][0] for r in rows),
                         control_checks=sum(bool(r['kept']) for r in items),
                         stress_checks=sum(r['stress'] is not None for r in items),
                         style_checks=sum(r.get('styles') is not None for r in items),
                         multiple_alternatives=sum((r.get('styles') or r.get('defense') or {}).get('alternatives', 0) > 1
                                                   for r in items),
                         ms_p50_p95_max=np.percentile([r['ms'] for r in items], [50, 95, 100]).tolist(),
                         win_delta=sum(r['win'] for r in items), total_gain=sum(r['diff'] for r in items))
    for key in ('mae', 'gap_error', 'diff'):
        out[key+'_change'] = statistics([r[profiles[-1]][key]-r[profiles[0]][key] for r in rows], 4000)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--offset', type=int, default=162_000_000)
    p.add_argument('--per-group', type=int, default=48)
    p.add_argument('--groups', nargs='+', choices=GROUPS+('short', 'joker'), default=GROUPS)
    p.add_argument('--candidate', choices=('landlord4', 'landlord5', 'landlord6'), default='landlord4')
    p.add_argument('--device', default='cuda')
    p.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    args = p.parse_args()
    if len(set(args.groups)) != len(args.groups):
        p.error('Duplicate groups')
    if args.per_group < 2:
        p.error('At least two observations per group required')
    torch.set_num_threads(1)
    actor, meta = load_policy(args.policy, torch.device('cpu'))
    names = {'landlord4': ('landlord3', 'landlord4'), 'landlord5': ('landlord4', 'landlord5'),
             'landlord6': ('landlord4', 'landlord5', 'landlord6')}[args.candidate]
    profiles = {n: load_search_profile(n) for n in names}
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with ExitStack() as stack:
        engines = {n: stack.enter_context(TimedSearch(actor, cfg, args.device)) for n, cfg in profiles.items()}
        net, other = load_policy(args.policy, torch.device(args.device))
        if other != meta:
            raise RuntimeError('Weights changed during benchmark')
        pure = SearchPolicy(net, load_search_profile('none'), device=args.device)
        pure.warmup()
        games = traces(net, pure.device, args.offset, max(512, args.per_group * 1024))
        with (args.out/'cases.jsonl').open('x') as f:
            for i, case in enumerate(choose(games, args.per_group, args.groups)):
                row = evaluate(case, engines, pure, i)
                row['group'] = args.groups[i % len(args.groups)]
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if (i+1)%12 == 0:
                    print(i+1, 'high-stakes positions', flush=True)
    stats = {k: summarize([r for r in rows if r['group'] == k], names) for k in args.groups}
    stats['all'] = summarize(rows, names)
    data = dict(policy=meta, groups=args.groups, opponent=digest(Path(profiles['landlord4'].opponent_model)),
                profiles={n: asdict(cfg) for n, cfg in profiles.items()}, offset=args.offset, stats=stats)
    (args.out/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    print(stats['all'])


if __name__ == '__main__':
    main()
