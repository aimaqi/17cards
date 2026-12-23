"""Paired farmer-seat and teammate decision ablations against one fixed landlord."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.bench_landlord import paired_games, public_rows, summarize, RULE
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.nn.farmers import GROUPS, stages
from ddz.train.arena import DEV_BASE, greedy, load_policy

# Bit order follows GROUPS. Each seat has a fresh lead, a response to the
# landlord and a response to the teammate, even after an intervening pass.
ALL = (1 << len(GROUPS)) - 1
SEATS = dict(base=0, down=7, up=56, both=ALL)
OMIT = dict(both=ALL, old_up_block=ALL ^ 16, old_down_lead=ALL ^ 1,
            old_partner=ALL ^ 36, old_up_lead=ALL ^ 8, old_down_block=ALL ^ 2,
            old_give=ALL, old_take=ALL)


def retain_baseline(arms, arm_id, phase, old_pass, new_pass):
    """Undo just one direction of a change on a teammate's trick."""
    partner = (phase == 2) | (phase == 5)
    give = (arm_id == arms.index('old_give')) & new_pass & ~old_pass
    take = (arm_id == arms.index('old_take')) & ~new_pass & old_pass
    return partner & (give | take)


def play(pool, seeds, base, candidate, landlord, device, arms, auction):
    masks = np.array(list(arms.values()))
    names = list(arms)

    def select(b):
        pub = b['public']
        action = greedy(base, b, device, False, auction == 'fixed')
        active = (pub[:,3] == 1) & (np.diff(b['offsets']) > 1)
        if landlord is not base:
            rows = np.flatnonzero(active & (pub[:,15] == 1))
            if len(rows):
                action[rows] = landlord.choose(public_rows(b, rows))
        phase = stages(torch.from_numpy(pub)).numpy()
        arm_id = b['slot_ids'] % len(arms)
        chosen = masks[arm_id] & (1 << phase)
        use = active & (pub[:,15] == 0) & (chosen != 0)
        if use.any() and candidate is not base:
            rows = np.flatnonzero(use)
            part = public_rows(b, rows)
            proposed = greedy(candidate, part, device, False, False)
            if 'old_give' in arms:
                kinds = part['legal_rec'][:,15]
                off = part['offsets'][:-1]
                keep = retain_baseline(names, arm_id[rows], phase[rows],
                                       kinds[off+action[rows]] == 0, kinds[off+proposed] == 0)
                proposed = np.where(keep, action[rows], proposed)
            action[rows] = proposed
        return action

    yield from paired_games(pool, seeds, arms, select)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--challenger', required=True)
    p.add_argument('--landlord', choices=['base','douzero-adp','douzero-wp','perfectdou'], default='base')
    p.add_argument('--auction', choices=['fixed','native'], default='fixed')
    p.add_argument('--offset', type=int, required=True)
    p.add_argument('--count', type=int, default=4096)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--resamples', type=int, default=2000)
    p.add_argument('--omit-each', action='store_true')
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if (args.count < 2 or args.offset < 0 or args.offset + args.count > 2**62
            or min(args.batch,args.resamples) < 1):
        p.error('Invalid development range or batch settings')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    base, source = load_policy(args.policy, device)
    arms = OMIT if args.omit_each else SEATS
    pool = _ddz_cpp.EnvPool(8, (len(arms)*args.batch+7)//8, False)
    scores = []
    with ExitStack() as stack:
        if args.challenger in ('douzero-adp','douzero-wp'):
            candidate = DouZero(args.challenger, device)
            challenger = candidate.meta
        else:
            candidate, challenger = load_policy(Path(args.challenger), device)
        if args.landlord == 'base':
            landlord = base
        elif args.landlord == 'perfectdou':
            from ddz.eval.perfect import PerfectDou
            landlord = PerfectDou(8)
            stack.callback(landlord.close)
        else:
            landlord = DouZero(args.landlord, device)
        args.out.mkdir(parents=True, exist_ok=False)
        path = args.out/'tables.jsonl'
        with path.open('x') as f:
            for start in range(0, args.count, args.batch):
                first = DEV_BASE + args.offset + start
                seeds = range(first, first + min(args.batch, args.count-start))
                for tables in play(pool, seeds, base, candidate, landlord, device, arms, args.auction):
                    scores.append([-r['reward'][r['landlord']] for r in tables.values()])
                    print(json.dumps(tables, separators=(',',':')), file=f)
                if start % (4*args.batch) == 0:
                    print(len(scores), '/', args.count, flush=True)
    stats = summarize(scores, arms, args.resamples)
    report = dict(base=source, candidate=challenger, landlord=source if landlord is base else landlord.meta,
                  rule=RULE, auction=args.auction, device=args.device, precision='fp32', batch=args.batch,
                  offset=args.offset, count=args.count, tables=len(arms)*len(scores),
                  masks=arms, groups=GROUPS, reference_arm=next(iter(arms)), results=stats,
                  tables_sha256=digest(path))
    (args.out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    for name, r in stats.items():
        print(name, 'farmer total', round(r['mean'],4), 'delta', round(r['score_change']['mean_diff'],4),
              'win pp', round(r['win_pp_change']['mean_diff'],3), flush=True)


if __name__ == '__main__':
    main()
