"""Evaluate one searching seat at a time against a matched all-greedy control."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from ddz import _ddz_search_cpp
from ddz.env.env import Env
from ddz.env.types import Phase
from ddz.eval.assets import digest
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.watchdog import TimedSearch
from ddz.train.arena import DEV_BASE, load_policy, replay, statistics


def play(seed, focal, pure, search, stream):
    env = Env()
    env.reset(seed, 'classic_rob_v1')
    rng = np.random.default_rng([20261213, stream, focal + 1])
    picks, calls, declines, decisions = [], [0]*3, [0]*3, []
    while True:
        choices = {}
        for seat in env.pending():
            legal = env.legal(seat)
            view = env.observe(seat)
            if env.phase == Phase.PLAY and seat == focal:
                t0 = time.perf_counter_ns()
                d = search.analyze(view, legal, rng=rng)
                ms = (time.perf_counter_ns()-t0)/1e6
                if search.error:
                    raise RuntimeError(search.error)
                move = d.action
                decisions.append(dict(ms=ms, mode=d.mode, worlds=d.worlds_completed,
                                      switched=d.switched_from_prior, discarded=d.discarded_batches,
                                      remaining=int(view.public[23:26].sum()), legal=len(legal)))
                if d.payoff_report is not None:
                    decisions[-1]['payoff'] = dict(proposal=d.payoff_report.proposal,
                                                    credit=d.payoff_report.credit)
                    if d.payoff_report.weights:
                        decisions[-1]['payoff'].update(weights=d.payoff_report.weights,
                                                      prefer_pass=d.payoff_report.prefer_pass)
            else:
                move = pure.analyze(view, legal).action
            idx = legal.index(move)
            if env.phase == Phase.CALL:
                calls[seat] += 1
                declines[seat] += int(idx == 0)
            choices[seat] = move
            picks.append(idx)
        result = env.step(choices)
        if result.liveness_fault:
            raise RuntimeError('Invalid game')
        if result.done:
            row = dict(focal=focal, seed=seed, rule_id='classic_rob_v1', landlord=env.landlord,
                       reward=result.reward.tolist(), robs=env.robs, bombs=env.bombs, rockets=env.rockets,
                       spring=result.spring, redeals=env.redeal_count, calls=calls, declines=declines,
                       liveness_fault=False, picks=picks, decisions=decisions)
            replay(row)
            return row


def summarize(groups, budget):
    diffs, turns = [], []
    for group in groups:
        base, *alternatives = group
        if ([r['focal'] for r in group] != [-1, 0, 1, 2]
                or len({(r['seed'], r['landlord'], r['robs'], r['redeals']) for r in group}) != 1):
            raise ValueError('Inconsistent seat replacement')
        diffs.append([(row['reward'][s]-base['reward'][s]) for s, row in enumerate(alternatives)])
        turns.extend(d for r in alternatives for d in r['decisions'])
    ms = np.array([d['ms'] for d in turns if d['legal'] > 1])
    x = np.array(diffs)
    landlord = np.array([g[0]['landlord'] for g in groups])
    return dict(seeds=len(groups), tables=4*len(groups), net=statistics(x.mean(1), 2000),
                roles={name: statistics(x[np.arange(len(x)), (landlord+i)%3], 2000)
                       for i, name in enumerate(('landlord', 'down', 'up'))},
                decisions=len(turns), discretionary=len(ms), switched=sum(d['switched'] for d in turns),
                fallback=sum(d['mode'].startswith('fallback') for d in turns),
                discarded=sum(d['discarded'] for d in turns), late=sum(d['ms'] >= budget for d in turns),
                ms_p50_p95_p99_max=np.percentile(ms, [50, 95, 99, 100]).tolist())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--profile', default='adaptive3')
    p.add_argument('--offset', type=int, default=73_000_000)
    p.add_argument('--count', type=int, default=64)
    args = p.parse_args(argv)
    if args.count < 2 or args.offset < 0 or args.offset + args.count > 2**62:
        p.error('Invalid development seed range')
    torch.set_num_threads(1)
    policy, meta = load_policy(args.policy, torch.device('cpu'))
    profile = load_search_profile(args.profile)
    args.out.mkdir(parents=True, exist_ok=False)
    groups = []
    path = args.out / 'matches.jsonl'
    with TimedSearch(policy, profile, args.device) as search, path.open('x') as f:
        pure = SearchPolicy(policy, load_search_profile('none'), device=args.device)
        pure.warmup()
        for i in range(args.count):
            group = [play(DEV_BASE + args.offset + i, seat, pure, search, i) for seat in (-1,0,1,2)]
            groups.append(group)
            print(json.dumps(group, separators=(',', ':')), file=f, flush=True)
            if i == 0 or (i+1)%8 == 0:
                print(i+1, 'deals', flush=True)
    stats = summarize(groups, profile.hard_deadline_ms)
    data = dict(profile=asdict(profile), policy=meta, torch=str(torch.__version__),
                engine=digest(Path(_ddz_search_cpp.__file__)), device=args.device,
                offset=args.offset, matches_sha256=digest(path), stats=stats)
    (args.out/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    print(stats)


if __name__ == '__main__':
    main()
