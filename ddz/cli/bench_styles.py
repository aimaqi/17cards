"""Full paired high-stakes games against independent frozen farmer teams."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ddz.cli.search_arena import play
from ddz.env.env import Env
from ddz.env.types import Phase
from ddz.eval.douzero import DouZero
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.watchdog import TimedSearch
from ddz.train.arena import DEV_BASE, load_policy, statistics

TEAMS = ('champion', 'douzero-adp', 'douzero-wp')
POLICIES = ('none', 'landlord4', 'landlord5')


class TablePolicy:
    """Auction, doubling and landlord prior are identical across matchups."""
    def __init__(self, pure, farmers):
        self.pure, self.farmers = pure, farmers

    def analyze(self, view, legal):
        if self.farmers is None or view.phase != Phase.PLAY or view.public[15] or len(legal) == 1:
            return self.pure.analyze(view, legal)
        b = dict(cards=view.cards[None], public=view.public[None],
                 hist=view.hist[None], mask=view.mask[None],
                 offsets=np.array([0, len(legal)], np.int32),
                 legal_rec=np.stack([m.to_numpy() for m in legal]))
        return SimpleNamespace(action=legal[int(self.farmers.choose(b)[0])])


def high_deals(pure, offset, count):
    """Qualify before any play, using only the native auction."""
    found = 0
    for i in range(max(512, count*100)):
        seed = DEV_BASE + offset + i
        env = Env()
        env.reset(seed, 'classic_rob_v1')
        while env.phase != Phase.PLAY:
            result = env.step({s: pure.analyze(env.observe(s), env.legal(s)).action for s in env.pending()})
            if result.done:
                raise RuntimeError('Auction ended without play')
        if env.robs >= 2:
            yield seed, env.landlord
            found += 1
            if found == count:
                return
    raise ValueError('Insufficient high-stakes deals')


class MatchedSearch:
    """Reuse identical public roots within one deal for the same profile and draw."""
    def __init__(self, worker):
        self.worker = worker
        self.cache = {}

    @property
    def error(self):
        return self.worker.error

    def analyze(self, view, legal, rng):
        draw = int(rng.integers(2**62))
        key = (view.seat, view.cards.tobytes(), view.public.tobytes(), view.hist[view.mask].tobytes(),
               tuple(legal), draw)
        if key not in self.cache:
            self.cache[key] = self.worker.analyze(view, legal, rng=np.random.default_rng(draw))
        return self.cache[key]


def summarize(groups, policies=POLICIES):
    out = {}
    for team in (*TEAMS, 'all'):
        names = TEAMS if team == 'all' else (team,)
        # Average within each seed for uncertainty, never treat repeated deals as independent.
        matrix = np.array([[[g[t][p]['reward'][g[t][p]['landlord']] for p in policies]
                            for t in names] for g in groups])
        stats = {}
        for i, name in enumerate(policies):
            x = matrix[:, :, i].flatten()
            low = np.sort(x)[:int(np.ceil(len(x)*.1))]
            stats[name] = dict(points=int(x.sum()), wins=int((x > 0).sum()), tables=len(x),
                               worst=int(x.min()), worst_decile=float(low.mean()), std=float(x.std()),
                               loss_32=int((x <= -32).sum()))
        stats['change'] = statistics((matrix[:, :, -1]-matrix[:, :, 1]).mean(1), 4000)
        if 'landlord6' in policies:
            stats['vs_landlord5'] = statistics((matrix[:, :, -1]-matrix[:, :, 2]).mean(1), 4000)
        out[team] = stats
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--offset', type=int, default=172_000_000)
    p.add_argument('--device', default='cuda')
    p.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    group = p.add_mutually_exclusive_group()
    group.add_argument('--payoff', action='store_true', help='Compare only P4-7 and P4-4 with the champion')
    group.add_argument('--defense', action='store_true', help='Also play P4-6 and compare to P4-4 and P4-5')
    args = p.parse_args()
    policies = POLICIES + (('landlord6',) if args.defense else ())
    if args.payoff:
        policies = ('none', 'landlord4', 'landlord7')
    if args.count < 2 or args.offset < 0 or args.offset+max(512, args.count*100) >= 2**62:
        p.error('Invalid development range')
    torch.set_num_threads(1)
    actor, meta = load_policy(args.policy, torch.device('cpu'))
    profiles = {n: load_search_profile(n) for n in policies[1:]}
    args.out.mkdir(parents=True, exist_ok=False)
    groups = []
    with ExitStack() as stack:
        engines = {n: stack.enter_context(TimedSearch(actor, cfg, args.device)) for n, cfg in profiles.items()}
        net, other = load_policy(args.policy, torch.device(args.device))
        if other != meta:
            raise RuntimeError('Weights changed during benchmark')
        pure = SearchPolicy(net, load_search_profile('none'), device=args.device)
        pure.warmup()
        teams = {n: DouZero(n, args.device) for n in TEAMS[1:]}
        with (args.out/'matches.jsonl').open('x') as f:
            for i, (seed, landlord) in enumerate(high_deals(pure, args.offset, args.count)):
                workers = {n: MatchedSearch(w) for n, w in engines.items()}
                group = {}
                for team in TEAMS:
                    table = TablePolicy(pure, teams.get(team))
                    rows = {'none': play(seed, -1, table, None, i)}
                    for n in (reversed(workers) if i % 2 else workers):
                        rows[n] = play(seed, landlord, table, workers[n], i)
                    if any(r['landlord'] != landlord or r['robs'] < 2 for r in rows.values()):
                        raise RuntimeError('Unmatched auction')
                    group[team] = rows
                groups.append(group)
                print(json.dumps(group, allow_nan=False), file=f, flush=True)
                print(i+1, 'deals', flush=True)
    stats = summarize(groups, policies)
    data = dict(policy=meta, profiles={n: asdict(cfg) for n, cfg in profiles.items()},
                farmers={n: team.meta for n, team in teams.items()}, offset=args.offset, stats=stats)
    (args.out/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    print(stats['all'])


if __name__ == '__main__':
    main()
