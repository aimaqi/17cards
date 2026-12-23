"""Replay batched FP32 decisions through the interactive advisor, one public hand at a time."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.cooperation_data import play
from ddz.env.env import Env
from ddz.env.public_tracker import PublicTableTracker
from ddz.env.types import ActionKind, Phase
from ddz.eval.assets import digest
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.train.arena import DEV_BASE, load_policy
from ddz.train.champion import RULE, atomic_json


def start(tracker, env):
    first = int(env.observe(0).public[4:7].argmax())
    tracker.start_classic_deal(env.hand_of(0), first_caller=first)


def check(actor, device, seeds):
    """Use the same local seat as the console, even after a redeal or simultaneous double."""
    pool = _ddz_cpp.EnvPool(8, (len(seeds)+7)//8, False)
    batch = play(pool, seeds, np.arange(len(seeds)), actor, device, None, 'self', 'native')
    engine = SearchPolicy(actor, load_search_profile('none'), device=device)
    engine.warmup()
    counts, timings, failures = Counter(), [], []
    for row in batch:
        env = Env()
        env.reset(row['seed'], RULE)
        tracker = PublicTableTracker(RULE)
        start(tracker, env)
        pos = 0
        while True:
            seats, phase = env.pending(), env.phase
            if not seats:
                raise ValueError('No seats in an unfinished table')
            actions = {s: env.legal(s)[row['picks'][pos+i]] for i, s in enumerate(seats)}
            if 0 in seats:
                legal = tracker.legal_for_me()
                view = tracker.build_policy_view(full_history=actor.cfg.uses_gru)
                expected = env.observe(0, full_history=actor.cfg.uses_gru)
                if (legal != env.legal(0) or phase != view.phase
                        or any(not np.array_equal(getattr(view, k), getattr(expected, k))
                               for k in ('cards', 'public', 'hist', 'mask'))):
                    raise ValueError(f"Live and batched state differ at seed {row['seed']} position {pos}")
                decision = engine.analyze(view, legal)
                name = (phase.name.lower() if phase != Phase.PLAY else
                        ('landlord', 'up', 'down')[tracker.landlord])
                counts[name] += 1
                if len(legal) > 1:
                    timings.append(decision.elapsed_ms)
                if decision.action != actions[0] or decision.mode.startswith('fallback'):
                    failures.append(dict(seed=row['seed'], pos=pos, role=name, mode=decision.mode,
                                         expected=legal.index(actions[0]), actual=legal.index(decision.action)))
            pos += len(actions)
            step = env.step(actions)
            seat = seats[0]
            if phase in (Phase.CALL, Phase.ROB):
                status = tracker.apply_auction(seat, actions[seat].kind in (ActionKind.CALL, ActionKind.ROB))
                if step.redealt:
                    if status != 'redeal':
                        raise ValueError('Redeal mismatch')
                    start(tracker, env)
                elif env.phase == Phase.DOUBLE:
                    tracker.reveal_bottom(env.public_bottom)
            elif phase == Phase.DOUBLE:
                tracker.apply_doubles(tuple(actions[i].kind == ActionKind.DOUBLE for i in range(3)))
            else:
                tracker.apply_play(seat, actions[seat])
            if step.done:
                if (tracker.phase != Phase.DONE or pos != len(row['picks'])
                        or step.reward.tolist() != row['reward']):
                    raise ValueError('Advisor replay did not reach the same settlement')
                break
    return dict(device=str(device), first_seed=seeds[0], tables=len(batch), choices=len(timings),
                checked=sum(counts.values()), phases=dict(counts), mismatches=failures,
                milliseconds=dict(zip(('median', 'p95', 'p99', 'max'),
                                      np.percentile(timings, [50, 95, 99, 100]).tolist())))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=128)
    p.add_argument('--offset', type=int, default=760000000)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = p.parse_args(argv)
    if (not 1 <= args.count <= 2048 or not 0 <= args.offset <= (1 << 62) - args.count
            or args.out.exists()):
        p.error('Invalid trial range or existing report')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    device = torch.device(args.device)
    actor, info = load_policy(args.policy, device)
    if info['trained_rule'] != RULE:
        p.error('Expected a classic policy')
    start_seed = DEV_BASE + args.offset
    report = check(actor, device, range(start_seed, start_seed+args.count))
    if digest(args.policy) != info['sha256']:
        raise ValueError('Model changed during replay')
    report['policy'] = info['sha256']
    atomic_json(args.out, report)
    print(json.dumps(report))
    if report['mismatches']:
        raise SystemExit('Some advisor decisions differ from the FP32 batch')


if __name__ == '__main__':
    main()
