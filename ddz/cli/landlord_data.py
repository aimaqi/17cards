"""Collect public landlord or farmer decisions with paired ADP and WP teacher scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.env.types import ActorBatch, CSR
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero, features
from ddz.nn.farmers import last_two
from ddz.train.arena import load_policy
from ddz.train.league import deal_seed


def episode_seed(index, farmers=False):
    if not 0 <= index < 1 << 48:
        raise ValueError('Specialist training range exceeded')
    return deal_seed(4242, (1 << (52 if farmers else 51)) + index)


def best(values, starts):
    lengths = np.diff(np.append(starts, len(values)))
    top = np.maximum.reduceat(values, starts)
    indices = np.where(values == np.repeat(top, lengths), np.arange(len(values)), len(values))
    return (np.minimum.reduceat(indices, starts)-starts).astype(np.int32)


@torch.inference_mode()
def collect(pool, policy, teachers, device, start, count, farmers=False):
    # The acting policy is fixed by role for a whole deal. Each farmer independently
    # rotates between the original, ADP and WP, covering all nine partnerships.
    plan = [_ddz_cpp.EpisodeSpec(i, episode_seed(start+i, farmers), 'classic_rob_v1', [0]*3)
            for i in range(count)]
    pool.reset_generation(plan)
    if pool.active_count() != count:
        raise ValueError('Expected one slot per deal')
    while not pool.is_done():
        b, = pool.gather_batches(True, 16)
        obs = ActorBatch(*(torch.from_numpy(b[k]).to(device) for k in ('cards','public','hist','mask')))
        csr = CSR(*(torch.from_numpy(b[k]).to(device) for k in ('legal_rec','offsets')))
        h = policy.encode(obs)
        if farmers:
            logits = policy._play(h, obs, csr, None).cpu().numpy()
        else:
            logits = policy._logits_from_h(h, obs.cards, csr).cpu().numpy()
        off = b['offsets']
        picks = best(logits, off[:-1])
        lengths = np.diff(off)
        pub = b['public']
        roles = (('landlord_down', 17, 1), ('landlord_up', 16, 3)) if farmers else (('landlord', 15, 1),)
        recent = last_two(obs) if farmers else None
        for role, column, stride in roles:
            eligible = (pub[:,3] == 1) & (pub[:,column] == 1) & (lengths > 1)
            rows = np.flatnonzero(eligible)
            if not len(rows):
                continue
            z, x, starts = features(b, rows, role)
            scores = []
            for player, teacher in enumerate(teachers, 1):
                # The upstream LSTM repeats history per legal action.
                v = np.concatenate([teacher.values(role, z[i:i+8192], x[i:i+8192])
                                    for i in range(0,len(x),8192)])
                scores.append(v)
                use = ((b['slot_ids'][rows] + start) // stride % 3) == player
                picks[rows[use]] = best(v, starts)[use]
            idx = np.arange(len(x)) + np.repeat(off[rows]-starts, lengths[rows])
            selected = torch.as_tensor(rows,device=device)
            item = dict(h=h[selected].half().cpu(),
                        cards=torch.from_numpy(b['cards'][rows]), public=torch.from_numpy(pub[rows]),
                        lengths=torch.from_numpy(lengths[rows]), rec=torch.from_numpy(b['legal_rec'][idx]),
                        base=torch.from_numpy(logits[idx]), q=torch.from_numpy(np.stack(scores, axis=1)))
            if farmers:
                item['recent'] = recent[selected].cpu()
            yield item
        pool.step_batches(b['slot_ids'],b['seats'],picks,np.zeros(len(picks),np.float32))
    results = pool.episode_results()
    if len(results) != count or any(r['liveness_fault'] for r in results):
        raise RuntimeError('Incomplete training deal')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--count', type=int, default=131072)
    p.add_argument('--farmers', action='store_true', help='Train farmers against the frozen specialist landlord')
    p.add_argument('--resume', action='store_true', help='Verify and skip completed data shards')
    p.add_argument('--device', default='cuda', choices=['cuda','cpu'])
    args = p.parse_args(argv)
    if args.offset < 0 or args.count < 1 or args.offset+args.count > 1 << 48:
        p.error('Invalid training range')
    device = torch.device(args.device)
    torch.set_num_threads(1)
    policy, meta = load_policy(args.policy, device)
    required = 'ddz_landlord_v1' if args.farmers else 'ddz_policy_v1.2'
    if meta['trained_rule'] != 'classic_rob_v1' or meta['schema'] != required:
        p.error(f'Expected a classic {required} policy')
    teachers = [DouZero(name, device) for name in ('douzero-adp','douzero-wp')]
    args.out.mkdir(parents=True,exist_ok=args.resume)
    pool = _ddz_cpp.EnvPool(8,64,False)
    manifest = dict(farmers=args.farmers,policy=meta,teachers=[t.meta for t in teachers],offset=args.offset,shards=[])
    first = args.offset
    if args.resume:
        prior = json.loads((args.out/'manifest.json').read_text())
        if (meta['sha256'] != prior['policy']['sha256'] or args.offset != prior['offset']
                or prior['teachers'] != manifest['teachers'] or prior.get('farmers',False) != args.farmers):
            p.error('Different source, offset or teachers')
        for row in prior['shards']:
            if (row['file'] != f'{first:012d}.pt' or not 1 <= row['deals'] <= 8192
                    or digest(args.out/row['file']) != row['sha256']):
                p.error('Invalid previous shard')
            first += row['deals']
        if first > args.offset+args.count:
            p.error('Completed more deals than requested')
        manifest['shards'] = prior['shards']
    start = time.monotonic()
    for offset in range(first,args.offset+args.count,8192):
        end = min(args.offset+args.count,offset+8192)
        chunks = []
        for i in range(offset,end,512):
            chunks.extend(collect(pool,policy,teachers,device,i,min(512,end-i),args.farmers))
        data = {k:torch.cat([b[k] for b in chunks]) for k in chunks[0]}
        if not all(torch.isfinite(data[k]).all() for k in ('q','base','h')):
            raise ValueError('Nonfinite model output')
        path = args.out/f'{offset:012d}.pt'
        with path.open('xb') as output:
            torch.save(data,output)
        row = dict(file=path.name, sha256=digest(path), deals=end-offset, rows=len(data['h']),
                   actions=len(data['rec']))
        manifest['shards'].append(row)
        tmp = args.out/'manifest.tmp'
        tmp.write_text(json.dumps(manifest,indent=2))
        tmp.replace(args.out/'manifest.json')
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print(end, row['rows'], 'rows', row['actions'], 'actions', round(time.monotonic()-start,1),'s')


if __name__ == '__main__':
    main()
