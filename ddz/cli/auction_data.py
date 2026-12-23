"""Matched YES/NO continuations for call, rob and simultaneous double decisions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from filelock import FileLock
import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.cooperation_data import SOURCE, combine, packed, play
from ddz.env.types import ActorBatch
from ddz.eval.assets import digest
from ddz.nn.auction import GROUPS, groups
from ddz.train.arena import load_policy
from ddz.train.champion import RULE, atomic_json
from ddz.train.checkpoint import _atomic_torch_save
from ddz.train.league import deal_seed

SCHEMA = 'ddz_auction_pairs_v1'
ROTATION = ('native', 'fixed', 'native', 'native')


def training_seed(index):
    if not 0 <= index < 1 << 48:
        raise ValueError('Invalid auction deal index')
    return deal_seed(4242, (1 << 59) + index)


@torch.inference_mode()
def encode(actor, b, rows, device):
    # Before revealing the doubles, history has at most four entries.
    if (b['mask'][rows].sum(1) > 4).any():
        raise RuntimeError('Unexpected bid history')
    visible = {k: b[k][rows] for k in ('cards', 'public')}
    obs = ActorBatch(*(torch.as_tensor(x, device=device) for x in
                       (*visible.values(), b['hist'][rows, :4], b['mask'][rows, :4])))
    h = actor.encode(obs)
    phase = obs.public[:, :3].long().argmax(1)
    scores = actor.bid_head(h)[torch.arange(len(h), device=device), phase]
    if not torch.isfinite(scores).all() or not torch.isfinite(h.half()).all():
        raise ValueError('Non-finite auction policy')
    return dict(**visible, h=h.half().cpu().numpy(), prior=(scores[:, 1]-scores[:, 0]).cpu().numpy())


def collect(pool, actor, device, auction, start, size):
    ids = np.arange(start, start+size)
    seeds = [training_seed(i) for i in range(start, start+size)]
    source = play(pool, seeds, ids, actor, device, None, 'self', auction)
    b = pool.build_train_batch(True, 16, True)
    slots = b['episode_ids']
    rows = np.flatnonzero(b['public'][:, 3] == 0)
    data = encode(actor, b, rows, device)
    start_row = np.maximum.accumulate(np.where(np.r_[True, np.diff(slots) != 0], np.arange(len(slots)), 0))
    pos = rows - start_row[rows]
    seats = b['seats'][rows].astype(np.int64)
    slots = slots[rows]
    original = b['picks'][rows]
    double = data['public'][:, 2].astype(bool)
    # Seat order in the trace is absolute. A fork of a simultaneous choice
    # must hold the *other two* declarations fixed and reveal all three at once.
    stop = np.where(double, pos-seats+3, pos+1)
    if not (np.diff(b['offsets'])[rows] == 2).all() or double.sum() != 3*size:
        raise RuntimeError('Expected binary decisions and three declarations per deal')
    pairs = []
    for lo in range(0, len(rows), size):
        part = slice(lo, lo+size)
        index = slots[part]
        prefixes = [source[s]['picks'][:end] for s, end in zip(index, stop[part], strict=True)]
        for t, p in zip(prefixes, pos[part], strict=True):
            t[p] ^= 1
        other = play(pool, [seeds[s] for s in index], ids[index], actor, device, None,
                     'self', auction, prefixes)
        for i, (s, branch, prefix) in enumerate(zip(index, other, prefixes, strict=True), lo):
            if branch['picks'][:len(prefix)] != prefix:
                raise RuntimeError('Auction intervention diverged')
            pairs.append((branch, source[s]) if original[i] else (source[s], branch))
    traces = packed([r['picks'] for pair in pairs for r in pair])
    if traces.max() <= np.iinfo(np.int16).max:
        traces = traces.astype(np.int16)
    rewards = np.asarray([[r['reward'] for r in pair] for pair in pairs], np.int64)
    redeals = np.asarray([[r['redeals'] for r in pair] for pair in pairs], np.int32)
    data.update(deal=ids[slots], pos=pos.astype(np.int32), seat=seats,
                root_redeal=b['redeal_idxs'][rows].astype(np.int32), original=original,
                rewards=rewards, redeals=redeals, traces=traces.reshape(len(rows), 2, -1))
    return {k: torch.from_numpy(v) for k, v in data.items()}


def outcomes(b):
    """Seat return at the current deal. A fresh deal has zero bootstrap value."""
    seat = b['seat'].long()
    final = b['rewards'].gather(2, seat[:, None, None].expand(-1, 2, 1)).squeeze(-1)
    if ((b['redeals'] < b['root_redeal'][:, None]).any() or (b['rewards'].sum(2) != 0).any()
            or (final == 0).any()):
        raise ValueError('Invalid auction settlement')
    return final.masked_fill(b['redeals'] > b['root_redeal'][:, None], 0).float()


def generate(args):
    device = torch.device(args.device)
    actor, meta = load_policy(args.policy, device)
    if meta['schema'] != 'ddz_team_v1' or meta['trained_rule'] != RULE or not actor.cfg.uses_gru:
        raise ValueError('Expected an unmodified P5 auction controller')
    lineup = ('native',) if args.native_only else ROTATION
    settings = dict(schema=SCHEMA, source=meta['sha256'], offset=args.offset, batch=args.batch,
                    blocks=args.blocks, lineup=list(lineup), engine=digest(Path(_ddz_cpp.__file__)))
    path = args.out/'manifest.json'
    info = dict(settings=settings, policy=meta, shards=[])
    if args.resume:
        info = json.loads(path.read_text())
        if info['settings'] != settings or len(info['shards']) > args.shards:
            raise ValueError('Changed auction data configuration')
        for i, row in enumerate(info['shards']):
            if row['file'] != f'{i:05d}.pt' or row['sha256'] != digest(args.out/row['file']):
                raise ValueError('Changed auction shard')
    else:
        atomic_json(path, info)
    pool = _ddz_cpp.EnvPool(10, (args.batch+9)//10, False)
    for i in range(len(info['shards']), args.shards):
        t = time.monotonic()
        start = args.offset+i*args.blocks*args.batch
        name = lineup[i % len(lineup)]
        data = combine([collect(pool, actor, device, name, start+j*args.batch, args.batch)
                        for j in range(args.blocks)])
        raw = outcomes(data)
        dest = args.out/f'{i:05d}.pt'
        _atomic_torch_save(data, dest)
        row = dict(file=dest.name, auction=name, start=start, deals=args.blocks*args.batch,
                   rows=len(data['h']), changed=int((raw[:, 0] != raw[:, 1]).sum()),
                   decisions=dict(zip(GROUPS, torch.bincount(groups(data['public']), minlength=5).tolist())),
                   sha256=digest(dest), seconds=time.monotonic()-t)
        info['shards'].append(row)
        atomic_json(path, info)
        print(i+1, name, row['rows'], 'pairs', row['changed'], 'different payouts',
              round(row['seconds'], 2), 's', flush=True)
        del data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, default=SOURCE)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--batch', type=int, default=1536)
    p.add_argument('--blocks', type=int, default=3)
    p.add_argument('--shards', type=int, default=12)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--native-only', action='store_true')
    args = p.parse_args(argv)
    if (min(args.batch, args.blocks, args.shards) < 1 or args.offset < 0
            or args.offset+args.shards*args.blocks*args.batch > 1 << 48):
        p.error('Invalid training range')
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    with FileLock(args.out/'.lock', timeout=0):
        generate(args)


if __name__ == '__main__':
    main()
