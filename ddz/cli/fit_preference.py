"""Refine only the incumbent's farmer head with paired action preferences."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from ddz.train.paired_data import load_shard
from ddz.cli.cooperation_data import SOURCE, RULE
from ddz.cli.fit_cooperation import split
from ddz.cli.train_landlord import batch_indices
from ddz.eval.assets import digest
from ddz.nn.farmers import GROUPS, SCHEMA
from ddz.train.arena import load_policy
from ddz.train.champion import atomic_json
from ddz.train.checkpoint import save_policy_only
from ddz.train.preference import evaluate_head, measure, objective, prepare


def read(folder, shards, device):
    parts = [prepare(load_shard(folder, row)) for row in shards]
    data = {k: torch.cat([part[k] for part in parts]) for k in parts[0]}
    sizes = data.pop('lengths').numpy().astype(np.int64)
    return ({k: v.to(device) for k, v in data.items()}, sizes.cumsum()-sizes, sizes)


def batches(dataset, order, batch):
    data, starts, sizes = dataset
    device = data['h'].device
    for lo in range(0, len(order), batch):
        rows = order[lo:lo+batch]
        off, idx = batch_indices(rows, starts, sizes)
        yield tuple(torch.from_numpy(a).to(device) for a in (rows, off, idx))


def summary(stats):
    n, weight, ce, kl, second, other, total, unit, wins, sq = stats.tolist()
    return dict(count=int(n), loss=ce/max(1., weight), kl=kl/max(1., n), second=int(second),
                other=int(other), matched_total=total, matched_units=unit, matched_wins=int(wins),
                sum_squares=sq)


@torch.inference_mode()
def validate(head, dataset, args):
    head.eval()
    data, _, sizes = dataset
    stats = data['logits'].new_zeros(6, 10, dtype=torch.float64)
    for rows, off, idx in batches(dataset, np.arange(len(sizes)), args.batch):
        result = evaluate_head(head, data, rows, off, idx)
        stats += measure(result, data, rows, args.power, args.slope)
    results = summary(stats.sum(0))
    results['groups'] = {name: summary(row) for name, row in zip(GROUPS, stats)}
    return results


def fit(actor, meta, train, valid, args, manifest):
    rng = np.random.default_rng(args.seed)
    actor.requires_grad_(False)
    head = actor.farmer_head.requires_grad_(True)
    optim = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.0001)
    data, _, sizes = train
    manifest['baseline'] = validate(head, valid, args)
    best = math.inf
    start = time.monotonic()
    for ep in range(args.epochs):
        head.train()
        order = rng.permutation(len(sizes))
        stats = data['logits'].new_zeros(3)
        for i, (rows, off, idx) in enumerate(batches(train, order, args.batch)):
            progress = (ep + i*args.batch/len(sizes))/args.epochs
            optim.param_groups[0]['lr'] = args.lr*(.55+.45*math.cos(progress*math.pi))
            optim.zero_grad(set_to_none=True)
            result = evaluate_head(head, data, rows, off, idx)
            cost, metrics = objective(result, data, rows, args.power, args.slope, args.anchor)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            stats += metrics*len(rows)
        check = validate(head, valid, args)
        record = dict(epoch=ep+1, seconds=time.monotonic()-start, train=(stats/len(sizes)).tolist(),
                      validation=check)
        manifest['epochs'].append(record)
        if check['loss'] < best:
            best = check['loss']
            dest = args.out/'policy_latest.pt'
            save_policy_only(dest, actor, RULE, meta['generation'], meta['total_rows'])
            manifest.update(selected=ep+1, sha256=digest(dest))
        atomic_json(args.out/'metrics.json', manifest)
        print(ep+1, round(check['loss'], 6), round(check['kl'], 5), check['second'], check['other'],
              check['matched_total'], check['matched_wins'], round(record['seconds'], 2), 's', flush=True)
    selected, saved = load_policy(args.out/'policy_latest.pt', torch.device('cpu'))
    frozen = actor.state_dict()
    if saved['sha256'] != manifest['sha256'] or digest(args.policy) != meta['sha256'] or any(
            not torch.equal(v, frozen[k].cpu()) for k, v in selected.state_dict().items()
            if not k.startswith('farmer_head.')):
        raise ValueError('Candidate did not preserve frozen parameters')
    print('selected', manifest['selected'], 'frozen parameters verified', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--policy', type=Path, default=SOURCE)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--shards', type=int)
    p.add_argument('--lr', type=float, default=.00004)
    p.add_argument('--power', type=float, default=.25)
    p.add_argument('--slope', type=float, default=.08)
    p.add_argument('--anchor', type=float, default=1.)
    p.add_argument('--seed', type=int, default=52002)
    args = p.parse_args(argv)
    info = json.loads((args.data/'manifest.json').read_text())
    limit = len(info['shards']) if args.shards is None else args.shards
    parts = split(info, limit)
    if (min(args.batch, args.epochs) < 1 or not 0 < args.lr < 1 or not 0 <= args.power <= 1
            or not 0 <= args.slope <= 1 or not 0 < args.anchor <= 100):
        p.error('Invalid preference training settings')
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    actor, meta = load_policy(args.policy, device)
    if (meta['schema'] != SCHEMA or meta['sha256'] != info['settings']['source']
            or meta['trained_rule'] != RULE or actor.cover != 'off' or not (actor.farmer_mix == 1).all()):
        p.error('Expected a matching P5 policy with an unmixed farmer head')
    args.out.mkdir(parents=True, exist_ok=False)
    valid = read(args.data, parts['validation'], device)
    train = read(args.data, parts['train'], device)
    cfg = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    manifest = dict(source=meta['sha256'], split=parts, settings=cfg, epochs=[], rows=len(train[-1]))
    print(len(train[-1]), 'train', len(valid[-1]), 'validation', flush=True)
    fit(actor, meta, train, valid, args, manifest)


if __name__ == '__main__':
    main()
