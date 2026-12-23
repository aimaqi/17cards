"""Replay selected paired roots to settlement with full landlord search on every later turn."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz.cli.bench_search import replay
from ddz.cli.bench_styles import TEAMS, TablePolicy
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.watchdog import TimedSearch
from ddz.train.arena import load_policy, play_indices


def select(b, used, count, shard):
    # No settlement labels or private information in this selection.
    pub = b['public']
    keep = ((pub[:, 35:38].sum(1) >= 2) & (b['move'][:, 15] < 13)
            & (pub[:, 23:26].sum(1) <= 34))
    rng = np.random.default_rng([481, shard])
    candidates = rng.permutation(torch.where(keep)[0].numpy())
    selected = []
    for want_pass in [True, False, None]:
        for ix in candidates:
            seed = b['seed'][ix].item()
            if seed in used or (want_pass is not None and bool(b['gap'][ix] <= 0) != want_pass):
                continue
            used.add(seed)
            selected.append(int(ix))
            if len(selected) >= (count+1)//2 and want_pass:
                break
            if len(selected) == count:
                break
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError('Insufficient disjoint high-stakes decisions')
    return selected


def complete(seed, prefix, action, table, worker):
    picks = prefix+[action]
    env = replay(seed, picks)
    landlord = env.landlord
    rng = np.random.default_rng([482, seed])
    searches = 0
    while True:
        seat, = env.pending()
        view, legal = env.observe(seat), env.legal(seat)
        if seat == landlord:
            d = worker.analyze(view, legal, rng=rng)
            if worker.error or d.mode.startswith('fallback') or d.discarded_batches:
                raise RuntimeError(worker.error or 'Incomplete continuation search')
            searches += int(len(legal) > 1)
        else:
            d = table.analyze(view, legal)
        picks.append(legal.index(d.action))
        result = env.step({seat: d.action})
        if result.done:
            break
    actual = play_indices(seed, 'classic_rob_v1', picks)
    if actual['reward'] != result.reward.tolist() or actual['liveness_fault']:
        raise RuntimeError('Bad replay')
    return dict(picks=picks, score=actual['reward'][landlord], searches=searches)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    p.add_argument('--groups', type=int, default=2)
    p.add_argument('--extend', type=Path, help='Reuse a completed prefix from the same training set')
    p.add_argument('--per-shard', type=int, default=4)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads((args.data/'manifest.json').read_text())
    if not 0 < args.groups <= manifest['groups']-2*max(1, manifest['groups']//8) or args.per_shard < 1:
        p.error('Use only training groups')
    if len(manifest['shards']) < 3*args.groups:
        p.error('Missing training shards')
    actor, meta = load_policy(args.policy, torch.device('cpu'))
    if meta['sha256'] != manifest['policy']['sha256']:
        p.error('Inconsistent actor')
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = load_search_profile('landlord4')
    used = set()
    earlier = []
    if args.extend:
        prior = json.loads((args.extend/'summary.json').read_text())
        old = args.extend/'pairs.jsonl'
        if (prior['actor'] != meta['sha256'] or prior['profile'] != cfg.profile_hash()
                or tuple(prior['teams']) != TEAMS or prior['sha256'] != digest(old)):
            raise ValueError('Changed continuation source')
        earlier = [json.loads(line) for line in old.read_text().splitlines()]
        if len(earlier) > 3*args.groups*args.per_shard:
            raise ValueError('Requested run shorter than prior data')
    with TimedSearch(actor, cfg, args.device) as worker, (args.out/'pairs.jsonl').open('x') as f:
        net, other = load_policy(args.policy, torch.device(args.device))
        if other != meta:
            raise ValueError('Weights changed during collection')
        pure = SearchPolicy(net, load_search_profile('none'), device=args.device)
        pure.warmup()
        tables = [TablePolicy(pure, None if i == 0 else DouZero(name, args.device))
                  for i, name in enumerate(TEAMS)]
        for i in range(3*args.groups):
            path = args.data/f'{i:04}.pt'
            if digest(path) != manifest['shards'][i]['sha256']:
                raise ValueError('Changed training features')
            data = torch.load(path, map_location='cpu', weights_only=True)
            lines = path.with_suffix('.jsonl').read_text().splitlines()
            for j in select(data, used, args.per_shard, i):
                root = json.loads(lines[j])
                seed, pos = root['base']['seed'], root['pos']
                prefix = root['base']['picks'][:pos]
                if earlier:
                    old_row = earlier.pop(0)
                    if (old_row['shard'], old_row['index'], old_row['seed'], old_row['pos']) != (i,j,seed,pos):
                        raise ValueError('Changed search training prefix')
                    runs = old_row['runs']
                else:
                    runs = [[complete(seed, prefix, a, t, worker) for a in (0, root['cover'])] for t in tables]
                row = dict(shard=i, index=j, seed=seed, pos=pos, runs=runs)
                print(json.dumps(row), file=f, flush=True)
                print(len(used), i, j, [[x['score'] for x in r] for r in runs], flush=True)
    log = args.out/'pairs.jsonl'
    (args.out/'summary.json').write_text(json.dumps(dict(actor=meta['sha256'], teams=TEAMS,
        profile=cfg.profile_hash(), deals=len(used), sha256=digest(log)), indent=2))


if __name__ == '__main__':
    main()
