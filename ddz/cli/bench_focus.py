"""Paired opening and farmer-response interventions, one public position per development deal."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from ddz import _ddz_search_cpp
from ddz.cli.bench_search import finish, positions, traces
from ddz.env.types import ActionKind
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.endgame import should_use_endgame
from ddz.search.rollout import run_rollout_batch
from ddz.search.sampler import sample_worlds
from ddz.search.watchdog import TimedSearch
from ddz.train.arena import load_policy, statistics


def choose(rows, count):
    """Alternate roles without looking at scores, model preferences or private cards."""
    taken = 0
    for row in rows:
        role = 'opening' if taken % 2 == 0 else 'partner'
        eligible = []
        for pos, view, legal in positions(row):
            pub = view.public
            landlord = int(pub[15:19].argmax())
            owner = int(pub[19:23].argmax())
            if role == 'opening':
                ok = landlord == 0 and pub[23] == 20 and len(legal) > 12
            else:
                ok = (landlord in (1, 2) and owner == 3-landlord and
                      not should_use_endgame(view))
            if ok:
                eligible.append((pos, view, legal))
        if not eligible:
            continue
        seed = row['seed']
        j = np.random.default_rng([19, seed]).integers(len(eligible))
        pos, view, legal = eligible[j]
        yield role, seed, row['picks'][:pos], view, legal
        taken += 1
        if taken == 2*count:
            return
    raise ValueError('Insufficient discretionary positions')


def independent_check(view, legal, moves, actor, profile, seed):
    """Only the two final recommendations are scored on fresh common random draws."""
    return float(paired_gaps(view, legal, moves, actor, profile, seed).mean())


def paired_gaps(view, legal, moves, actor, profile, seed, batches=2):
    """Compare a proposed move to the baseline on independent common worlds."""
    if len(moves) != 2 or batches < 1:
        raise ValueError('Expected two actions and at least one batch')
    _, beta = actor._root_forward(view, legal)
    rng = np.random.default_rng([93, seed])
    candidates = np.stack([a.to_numpy() for a in moves])
    gaps = []
    for _ in range(batches):
        sample = sample_worlds(view, beta, 256, profile.tau_b, int(rng.integers(1, 2**62)))
        if not sample.feasible or len(sample.worlds) != 256:
            raise RuntimeError('Incomplete independent samples')
        ok, scores = run_rollout_batch(
            view, candidates, sample.worlds, actor.policy, actor.device,
            int(rng.integers(1, 2**62)), _ddz_search_cpp.steady_clock_ns() + 30_000_000_000,
            temperature=profile.rollout_temperature, num_threads=profile.num_threads)
        if not ok or scores.shape != (256, 2):
            raise RuntimeError('Incomplete independent simulation')
        gaps.extend(scores[:, 1] - scores[:, 0])
    return np.asarray(gaps, dtype=np.float64)


def evaluate(case, workers, pure, reverse):
    role, seed, prefix, view, legal = case
    results = {}
    for name in (reversed(workers) if reverse else workers):
        engine = workers[name]
        start = time.perf_counter_ns()
        d = engine.analyze(view, legal, rng=np.random.default_rng([17, seed]))
        ms = (time.perf_counter_ns()-start)/1e6
        if engine.error:
            raise RuntimeError(engine.error)
        results[name] = dict(idx=legal.index(d.action), action=str(d.action),
                             passed=d.action.kind == ActionKind.PASS,
                             width=len(d.candidates), focus=d.focus, mode=d.mode,
                             worlds=d.worlds_completed, discarded=d.discarded_batches, ms=ms)
    moves = [legal[results[k]['idx']] for k in workers]
    actual = 0
    estimated = 0.
    if moves[0] != moves[1]:
        actual = finish(seed, prefix, moves[1], pure) - finish(seed, prefix, moves[0], pure)
        estimated = independent_check(view, legal, moves, pure, workers['adaptive3'].profile, seed)
    return dict(seed=seed, prefix=prefix, role=role, seat=view.seat, legal=len(legal),
                changed=moves[0] != moves[1], greedy_delta=actual, simulation_delta=estimated, **results)


def summarize(rows):
    out = dict(n=len(rows), changed=sum(r['changed'] for r in rows))
    for metric in ('greedy_delta', 'simulation_delta'):
        diffs = np.array([r[metric] for r in rows])
        out[metric] = dict(positive=int((diffs > 0).sum()), negative=int((diffs < 0).sum()),
                           **statistics(diffs, 2000))
    for name in ('adaptive3', 'focus3'):
        decisions = [r[name] for r in rows]
        ms = np.array([d['ms'] for d in decisions])
        out[name] = dict(ms_p50_p95_p99_max=np.percentile(ms, [50, 95, 99, 100]).tolist(),
                         worlds=float(np.mean([d['worlds'] for d in decisions])),
                         extra=sum(d['worlds'] > 128 for d in decisions),
                         passes=sum(d['passed'] for d in decisions),
                         fallback=sum(d['mode'].startswith('fallback') for d in decisions),
                         discarded=sum(d['discarded'] for d in decisions), late=int((ms >= 3000).sum()))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--per-role', type=int, default=40)
    parser.add_argument('--offset', type=int, default=76_000_000)
    args = parser.parse_args(argv)
    if args.per_role < 2:
        parser.error('Need at least two deals per role')
    torch.set_num_threads(1)
    actor, meta = load_policy(args.policy, torch.device('cpu'))
    profiles = {k: load_search_profile(k) for k in ('adaptive3', 'focus3')}
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with ExitStack() as ctx:
        workers = {name: ctx.enter_context(TimedSearch(actor, profile, args.device))
                   for name, profile in profiles.items()}
        # Keep the weights shared with both workers on CPU.
        evaluator, _ = load_policy(args.policy, torch.device(args.device))
        pure = SearchPolicy(evaluator, load_search_profile('none'), device=args.device)
        games = traces(evaluator, pure.device, args.offset, max(128, args.per_role*6))
        with (args.out/'cases.jsonl').open('x') as f:
            for i, case in enumerate(choose(games, args.per_role)):
                row = evaluate(case, workers, pure, reverse=(i//2)%2 == 1)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if len(rows)%16 == 0:
                    print(len(rows), 'positions', flush=True)
    stats = {role: summarize([r for r in rows if r['role']==role]) for role in ('opening', 'partner')}
    data = dict(policy=meta, device=args.device, torch=str(torch.__version__), offset=args.offset,
                profiles={k: asdict(v) for k,v in profiles.items()}, stats=stats)
    (args.out/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
