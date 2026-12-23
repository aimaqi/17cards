"""Fit and validate a seat-payoff auction model on disjoint deal ranges."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch

from ddz.cli.auction_data import SCHEMA, SOURCE, outcomes
from ddz.train.paired_data import read_rows, take
from ddz.eval.assets import digest
from ddz.nn.auction import AuctionNet, groups
from ddz.train.auction import INPUTS, forecast, loss, metrics
from ddz.train.champion import atomic_json
from ddz.train.checkpoint import _atomic_torch_save

MODEL = 'ddz_bid_preferences_v1'


def split(info, limit, hold):
    cfg = info['settings']
    width = len(cfg['lineup'])
    size = cfg['batch']*cfg['blocks']
    if (cfg['schema'] != SCHEMA or hold < width or hold % width
            or not 2*hold+width <= limit <= len(info['shards'])):
        raise ValueError('Need at least one full rotation per split')
    rows = info['shards'][:limit]
    for i, r in enumerate(rows):
        if (r['file'] != f'{i:05d}.pt' or r['start'] != cfg['offset']+i*size or r['deals'] != size
                or r['auction'] != cfg['lineup'][i % width]):
            raise ValueError('Overlapping or misaligned auction deal ranges')
    return dict(validation=rows[:hold], test=rows[hold:2*hold], train=rows[2*hold:])


def read(folder, shards, device, plans=False):
    def prepare(b):
        if b['public'][:, 3].any() or (b['public'][:, 39:48:3] != 1).any():
            raise ValueError('Invalid auction training observations')
        cols = dict(raw=outcomes(b), **{k: b[k] for k in INPUTS})
        if plans:
            from ddz.nn.plans import plan_hands
            cols['plan'] = plan_hands(b['cards'][:, 0]).to(torch.int16)
        return cols

    return read_rows(folder, shards, device, prepare)


@torch.inference_mode()
def predict(net, data, batch):
    net.eval()
    z = torch.cat([forecast(net, take(data, slice(i, i+batch)))[0]
                   for i in range(0, len(data['h']), batch)])
    if not torch.isfinite(z).all():
        raise ValueError('Non-finite auction preference')
    return z


def restore(path, expected, device):
    raw = torch.load(path, weights_only=True, map_location='cpu')
    if raw['schema'] != MODEL or raw['source'] != expected:
        raise ValueError('Mismatched source or auction model')
    net = AuctionNet(raw['trunk_dim'], plans=raw['settings'].get('plans', False),
                     strength=raw['settings'].get('strength', False))
    net.load_state_dict(raw['model'], strict=True)
    if not all(torch.isfinite(x).all() for x in net.parameters()):
        raise ValueError('Invalid auction model')
    return net.to(device).eval().requires_grad_(False), raw


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--policy', type=Path, default=SOURCE)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--shards', type=int)
    p.add_argument('--hold', type=int, default=8)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--power', type=float, default=.25)
    p.add_argument('--seed', type=int, default=52003)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--plans', action='store_true')
    p.add_argument('--strength', action='store_true', help='Rank control and bottom-card completion probabilities')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args(argv)
    info = json.loads((args.data/'manifest.json').read_text())
    n = args.shards if args.shards is not None else len(info['shards'])
    partitions = split(info, n, args.hold)
    source = info['settings']['source']
    if (source != digest(args.policy) or min(args.batch, args.epochs) < 1 or not 0 < args.lr < 1
            or not 0 <= args.power <= 1):
        p.error('Invalid policy or learning settings')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    start = time.monotonic()
    valid = read(args.data, partitions['validation'], device, args.plans)
    train = read(args.data, partitions['train'], device, args.plans)
    dim = train['h'].size(1)
    rows = len(train['h'])
    net = AuctionNet(dim, plans=args.plans, strength=args.strength).to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=.01)
    cfg = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    baseline = valid['prior']/net.scale[groups(valid['public'])]
    manifest = dict(source=source, settings=cfg, split=partitions, rows=rows, epochs=[],
                    baseline=metrics(valid, baseline, args.power))
    best = float('inf')
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    print(rows, 'training rows', len(valid['h']), 'validation rows', round(time.monotonic()-start, 2),
          's', flush=True)
    for epoch in range(1, args.epochs+1):
        net.train()
        order = torch.randperm(rows, device=device)
        totals = order.new_zeros(3, dtype=torch.float)
        for lo in range(0, rows, args.batch):
            progress = (epoch-1+lo/rows)/args.epochs
            optim.param_groups[0]['lr'] = args.lr*(.55+.45*math.cos(progress*math.pi))
            ix = order[lo:lo+args.batch]
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                val, stats = loss(net, take(train, ix), args.power)
            val.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            totals += stats*len(ix)
        z = predict(net, valid, args.batch)
        check = metrics(valid, z, args.power)
        elapsed = time.monotonic()-start
        manifest['epochs'].append(dict(epoch=epoch, train=(totals/rows).tolist(),
                                       validation=check, seconds=elapsed))
        if check['loss'] < best:
            best = check['loss']
            manifest['selected'] = epoch
            raw = dict(schema=MODEL, source=source, trunk_dim=dim, model=net.state_dict(),
                       rows=rows, epoch=epoch, settings=cfg)
            _atomic_torch_save(raw, args.out/'bid.pt')
            manifest['sha256'] = digest(args.out/'bid.pt')
        atomic_json(args.out/'metrics.json', manifest)
        print(epoch, round(check['loss'], 6), check['changes'], check['total'],
              round(check['sum_squares']**.5, 1), round(elapsed, 1), 's', flush=True)
    _, ck = restore(args.out/'bid.pt', source, device)
    if ck['epoch'] != manifest['selected'] or digest(args.policy) != source:
        raise ValueError('Model changed while training')
    print('selected', ck['epoch'], flush=True)


if __name__ == '__main__':
    main()
