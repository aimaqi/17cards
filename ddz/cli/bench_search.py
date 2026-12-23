"""Frozen development deals: calibrate hidden-card predictions or compare one search intervention."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from ddz import _ddz_cpp, _ddz_search_cpp
from ddz.env.env import Env
from ddz.env.types import Phase
from ddz.eval.assets import digest
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.sampler import joint_nll, sample_worlds
from ddz.train.arena import DEV_BASE, greedy, load_policy, statistics

RULE = 'classic_rob_v1'


def traces(policy, device, offset, count):
    """One all-policy table per seed. Fixed batch size keeps prefixes reproducible."""
    if offset < 0 or count < 1 or offset + count > 2**62:
        raise ValueError('Invalid development range')
    yield from policy_traces(policy, device, range(DEV_BASE + offset, DEV_BASE + offset + count))


def policy_traces(policy, device, seeds):
    """Run all-policy deals from an explicit seed sequence, in the supplied order."""
    count = len(seeds)
    pool = _ddz_cpp.EnvPool(8, 16, False)
    for start in range(0, count, 128):
        specs = [_ddz_cpp.EpisodeSpec(i, seeds[i], RULE, [0, 0, 0])
                 for i in range(start, min(start + 128, count))]
        pool.reset_generation(specs)
        while not pool.is_done():
            b, = pool.gather_batches(True, 16)
            picks = greedy(policy, b, device, False, False)
            pool.step_batches(b['slot_ids'], b['seats'], picks, np.zeros(len(picks), np.float32))
        for row in sorted(pool.episode_results(), key=lambda r: r['episode_id']):
            if row['liveness_fault']:
                raise RuntimeError('Invalid reference deal')
            yield row


def positions(row):
    env = Env()
    env.reset(row['seed'], RULE)
    pos = 0
    while True:
        choices = {}
        for seat in env.pending():
            actions = env.legal(seat)
            if env.phase == Phase.PLAY and len(actions) > 1:
                yield pos, env.observe(seat), actions
            choices[seat] = actions[row['picks'][pos]]
            pos += 1
        result = env.step(choices)
        if result.done:
            if result.reward.tolist() != row['reward'] or pos != len(row['picks']):
                raise ValueError('Reference replay mismatch')
            return


def replay(seed, prefix):
    env = Env()
    env.reset(seed, RULE)
    pos = 0
    while pos < len(prefix):
        choices = {}
        for seat in env.pending():
            choices[seat] = env.legal(seat)[prefix[pos]]
            pos += 1
        if env.step(choices).done:
            raise ValueError('Terminal prefix')
    return env


def finish(seed, prefix, action, pure):
    """Independent adjudicator. Re-run the public prefix and play all three seats greedily."""
    env = replay(seed, prefix)
    root, = env.pending()
    if action not in env.legal(root):
        raise ValueError('Illegal recommendation')
    result = env.step({root: action})
    while not result.done:
        seat, = env.pending()
        legal = env.legal(seat)
        move = pure.analyze(env.observe(seat), legal).action
        result = env.step({seat: move})
    if result.liveness_fault:
        raise RuntimeError('Invalid continuation')
    return int(result.reward[root])


def belief_metrics(samples):
    prob, target = np.concatenate(samples, axis=1)
    bins = np.minimum((prob * 10).astype(int), 9)
    ece = sum(abs((prob - target)[bins == i].sum()) for i in range(10)) / len(prob)
    return dict(brier=float(np.mean((prob - target)**2)), ece=float(ece))


def calibrate(rows, policy):
    losses = {x: [] for x in (0., .5, .65, .8, .9, 1., 1.2, 1.5, 2.)}
    events = {x: [] for x in (0., .9, 1.)}
    for row in rows:
        states = list(positions(row))
        for pos, view, legal in states[::6]:
            _, beta = policy._root_forward(view, legal)
            # Scoring only. Labels are never passed to the search policy.
            truth = replay(row['seed'], row['picks'][:pos]).training_state(view.seat).private
            for tau in losses:
                scores = beta if tau else np.zeros_like(beta)
                nll = joint_nll(view, truth, scores, tau or 1.)
                if not np.isfinite(nll):
                    raise ValueError('Invalid belief score')
                losses[tau].append(nll)
                if tau in events:
                    sampled = sample_worlds(view, scores, 512, tau or 1., seed=2026+len(losses[tau]))
                    hands = sampled.worlds
                    if (not sampled.feasible or sampled.used_uniform_fallback or len(hands) != 512
                            or not (hands.sum(1) == view.cards[6]).all()
                            or not (hands.sum(2) == truth.sum(1)).all()):
                        raise ValueError('Invalid hidden hand samples')
                    for rel in (1, 2):
                        if view.public[15+rel]:
                            lower = view.cards[4].astype(int) - view.cards[1+rel]
                            if (hands[:, rel-1] < lower).any():
                                raise ValueError('Bottom card constraint violated')
                    events[tau].append(np.stack([(hands[:, :2] > 0).mean(0).ravel(),
                                                 (truth[:2] > 0).ravel()]))
    return dict(states=len(losses[0.]), nll={str(k): float(np.mean(v)) for k, v in losses.items()},
                marginal={str(k): belief_metrics(v) for k, v in events.items()})


def choose_position(row):
    states = list(positions(row))
    if not states:
        raise ValueError('No discretionary move')
    targets = (54, 36, 24, 18, 14, 10)
    target = targets[row['episode_id'] % len(targets)]
    return min(states, key=lambda s: abs(int(s[1].public[23:26].sum()) - target))


def benchmark(rows, pure, search, file):
    results = []
    for j, row in enumerate(rows):
        pos, view, legal = choose_position(row)
        prefix = row['picks'][:pos]
        rng = np.random.default_rng([2026, j])
        prior = pure.analyze(view, legal).action
        begin = time.perf_counter_ns()
        dec = search.analyze(view, legal, rng=rng)
        ms = (time.perf_counter_ns() - begin) / 1e6
        if dec.action not in legal:
            raise ValueError('Illegal result')
        delta = 0
        if dec.action != prior:
            delta = (finish(row['seed'], prefix, dec.action, pure)
                     - finish(row['seed'], prefix, prior, pure))
        entry = dict(seed=row['seed'], prefix=prefix, seat=view.seat, remaining=int(view.public[23:26].sum()),
                     legal=len(legal), prior=legal.index(prior), action=legal.index(dec.action), mode=dec.mode,
                     worlds=dec.worlds_completed, batches=dec.batches_completed, nodes=dec.nodes_searched,
                     ms=ms, delta=delta, switched=dec.action != prior,
                     discarded=getattr(dec, 'discarded_batches', None))  # legacy search did not report this
        print(json.dumps(entry), file=file, flush=True)
        results.append(entry)
        if (j+1) % 32 == 0:
            print(j+1, 'positions', flush=True)
    delta = np.array([r['delta'] for r in results])
    ms = np.array([r['ms'] for r in results])
    return dict(n=len(delta), changed=sum(r['switched'] for r in results), better=int((delta > 0).sum()),
                worse=int((delta < 0).sum()), paired=statistics(delta, 2000),
                worlds=float(np.mean([r['worlds'] for r in results])),
                fallback=sum(r['mode'].startswith('fallback') for r in results),
                late=int((ms >= search.profile.hard_deadline_ms).sum()),
                ms_p50_p95_p99_max=np.percentile(ms, [50, 95, 99, 100]).tolist())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--profile', default='standard3')
    p.add_argument('--offset', type=int, default=71_000_000)
    p.add_argument('--count', type=int, default=128)
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--uniform-belief', action='store_true')
    p.add_argument('--endgame-cards', type=int, help='Only trigger exact search at or below this total')
    p.add_argument('--rollout-temperature', type=float)
    p.add_argument('--kappa', type=float)
    p.add_argument('--max-worlds', type=int)
    args = p.parse_args(argv)
    if args.count < 2:
        p.error('Need at least two deals')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    actor, meta = load_policy(args.policy, device)
    pure = SearchPolicy(actor, load_search_profile('none'), device=device)
    profile = load_search_profile(args.profile)
    overrides = {key: getattr(args, key) for key in
                 ('endgame_cards', 'rollout_temperature', 'kappa', 'max_worlds') if getattr(args, key) is not None}
    if args.endgame_cards is not None:
        overrides['endgame_single_max_total'] = 0
    if args.uniform_belief:
        overrides['uniform_belief'] = True
    search = SearchPolicy(actor, replace(profile, **overrides), device=device)
    search.warmup()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = list(traces(actor, device, args.offset, args.count))
    with (args.out / 'positions.jsonl').open('x') as f:
        stats = calibrate(rows, pure) if args.calibrate else benchmark(rows, pure, search, f)
    data = dict(policy=meta, offset=args.offset, count=args.count, device=args.device,
                profile=asdict(search.profile), torch=str(torch.__version__),
                engine=digest(Path(_ddz_search_cpp.__file__)), stats=stats)
    (args.out/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    print(stats)


if __name__ == '__main__':
    main()
