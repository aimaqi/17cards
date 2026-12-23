"""Matched and independent public trajectories against three frozen farmer teams."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.bench_styles import TEAMS
from ddz.cli.response_data import collect
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.train.arena import load_policy
from ddz.train.league import deal_seed


def seeds_for(offset, group, team, size):
    common = size//4
    unique = size-common
    begin = offset+group*(common+3*unique)
    return [deal_seed(4242, (1 << 55)+begin+i+(team*unique if i >= common else 0))
            for i in range(size)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--groups', type=int, default=24)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--device', default='cuda')
    a = parser.parse_args()
    if a.groups < 3 or a.batch < 4 or a.offset < 0 or a.offset+3*a.groups*a.batch > 1 << 48:
        parser.error('Invalid training bounds')
    torch.set_num_threads(1)
    device = torch.device(a.device)
    actor, meta = load_policy(a.policy, device)
    if meta['schema'] != 'ddz_team_v1' or meta['trained_rule'] != 'classic_rob_v1':
        parser.error('Expected the P4 team')
    a.out.mkdir(parents=True, exist_ok=False)
    teams = [None] + [DouZero(t, device) for t in TEAMS[1:]]
    pool = _ddz_cpp.EnvPool(8, (a.batch+7)//8, False)
    info = dict(policy=meta, batch=a.batch, groups=a.groups, offset=a.offset,
                teams=TEAMS, farmers=[t.meta for t in teams[1:]], shards=[])
    for group in range(a.groups):
        for team, farmer in enumerate(teams):
            seeds = seeds_for(a.offset, group, team, a.batch)
            log = a.out/f'{len(info["shards"]):04}.jsonl'
            with log.open('x') as f:
                data = collect(pool, seeds, actor, device, f, np.random.default_rng([480, group, a.offset]),
                               farmers=farmer, with_history=True)
            if data is None:
                raise ValueError('No eligible follow')
            path = log.with_suffix('.pt')
            torch.save(data, path)
            high = int((data['public'][:, 35:38].sum(1) >= 2).sum())
            info['shards'].append(dict(group=group, team=team, rows=len(data['seed']), high=high,
                                       sha256=digest(path), log=digest(log)))
            tmp = a.out/'manifest.tmp'
            tmp.write_text(json.dumps(info, indent=2))
            tmp.replace(a.out/'manifest.json')
            print(group, TEAMS[team], len(data['seed']), high, flush=True)


if __name__ == '__main__':
    main()
