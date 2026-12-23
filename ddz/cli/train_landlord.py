"""Fit a public landlord or farmer head. No optimizer state or PPO checkpoint is changed."""
from __future__ import annotations

import argparse
import json
from math import cos, pi
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from ddz.eval.assets import digest
from ddz.nn.farmers import GROUPS, TeamPolicy, stages as farmer_stages
from ddz.nn.landlord import LandlordPolicy, SCHEMA, stages
from ddz.obs.csr import segment_log_softmax, segment_owner
from ddz.train.arena import load_policy
from ddz.train.checkpoint import _atomic_torch_save


def targets(q, offsets, owner, adp):
    """Mix teacher distributions and their best legal choices within each state."""
    probs = []
    for scores, temperature in zip(q.T, (.11, .065), strict=True):
        soft = segment_log_softmax(scores/temperature, offsets, owner).exp()
        top = scores.new_full((len(offsets)-1,), -torch.inf)
        top.scatter_reduce_(0, owner, scores, reduce='amax')
        hit = (scores == top[owner]).float()
        ties = torch.zeros_like(top).scatter_add_(0, owner, hit)
        probs.append(.65*soft + .35*hit/ties[owner])
    return adp*probs[0] + (1-adp)*probs[1]


def batch_indices(rows, starts, lengths):
    sizes = lengths[rows]
    off = np.r_[0, sizes.cumsum()]
    idx = np.arange(off[-1]) + np.repeat(starts[rows] - off[:-1], sizes)
    return off, idx


def fit(policy, data, device, args):
    lengths = data.pop('lengths').cpu().numpy()
    starts = lengths.cumsum()-lengths
    if (lengths < 2).any() or lengths.sum() != len(data['rec']):
        raise ValueError('Invalid training rows')
    rng = np.random.default_rng(args.seed)
    policy.requires_grad_(False)
    farmers = isinstance(policy, TeamPolicy)
    head = (policy.farmer_head if farmers else policy.landlord_head).requires_grad_(True).train()
    if farmers:
        pub = data['public']
        if not ((pub[:,3] == 1) & (pub[:,16:18].sum(1) == 1)).all():
            raise ValueError('Farmer-only rows expected')
        # Slightly favor leading and responses to a teammate over the more common
        # responses to the landlord. Avoid forcing a fixed pass rate.
        weight = data['base'].new_tensor([1.5,1.,1.4,1.5,1.,1.4])
    optim = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    history = []
    begin = time.monotonic()
    for ep in range(args.epochs):
        order = rng.permutation(len(lengths))
        losses = torch.zeros(len(GROUPS) if farmers else 3,device=device)
        counts = torch.zeros_like(losses)
        for i in range(0,len(order),args.batch):
            rows = order[i:i+args.batch]
            off, idx = batch_indices(rows, starts, lengths)
            off, idx, rows = (torch.from_numpy(a).to(device) for a in (off,idx,rows))
            owner = segment_owner(off,total_actions=len(idx))
            target = targets(data['q'][idx], off, owner, args.adp)
            public = data['public'][rows]
            extra = (data['recent'][rows],) if farmers else ()
            with torch.amp.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
                scores = head(data['h'][rows].float(),data['cards'][rows],public,
                              data['rec'][idx],owner,data['base'][idx],*extra)
            lp = segment_log_softmax(scores,off,owner)
            group = farmer_stages(public) if farmers else stages(public)
            weights = weight[group] if farmers else torch.where(group == 0, 2., 1.)
            ce = lp.new_zeros(len(rows)).scatter_add_(0,owner,-target*lp)
            loss = (ce*weights).sum()/weights.sum()
            progress = (ep+i/len(order))/args.epochs
            optim.param_groups[0]['lr'] = args.lr*(.55+.45*cos(progress*pi))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
            optim.step()
            losses.scatter_add_(0,group,ce.detach())
            counts.scatter_add_(0,group,torch.ones_like(ce))
        history.append(dict(epoch=ep+1,counts=counts.int().tolist(),
                            cross_entropy=(losses/counts.clamp_min(1)).tolist()))
        print(history[-1],round(time.monotonic()-begin,1),'s',flush=True)
    return history


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--farmers', action='store_true', help='Keep the landlord specialist frozen and add the farmer head')
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cuda','cpu'],default='cuda')
    p.add_argument('--shards', type=int)
    p.add_argument('--epochs', type=int,default=8)
    p.add_argument('--batch', type=int,default=1024)
    p.add_argument('--lr', type=float,default=.0015)
    p.add_argument('--adp', type=float,default=.75)
    p.add_argument('--seed', type=int,default=2026)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    base, meta = load_policy(args.policy,torch.device('cpu'))
    manifest = json.loads((args.data/'manifest.json').read_text())
    shards = manifest['shards']
    if args.shards is not None:
        if not 1 <= args.shards <= len(shards):
            p.error('Unavailable shard range')
        shards = shards[:args.shards]
    required = SCHEMA if args.farmers else 'ddz_policy_v1.2'
    if (not shards or min(args.epochs,args.batch)<1 or not 0<args.lr<1 or not 0<=args.adp<=1
            or manifest.get('farmers',False) != args.farmers
            or manifest['policy']['sha256'] != meta['sha256'] or meta['schema'] != required
            or meta['trained_rule'] != 'classic_rob_v1'):
        p.error('Invalid settings or wrong source policy')
    args.out.mkdir(parents=True,exist_ok=False)
    parts = []
    for shard in shards:
        path = args.data/shard['file']
        if digest(path) != shard['sha256']:
            raise ValueError('Training shard checksum mismatch')
        parts.append(torch.load(path,weights_only=True,map_location='cpu'))
    data = {k:torch.cat([v[k] for v in parts]).to(device) for k in parts[0]}
    del parts
    policy = (TeamPolicy(base) if args.farmers else LandlordPolicy(base)).to(device)
    print(len(data['h']),'positions',len(data['rec']),'actions',flush=True)
    history = fit(policy,data,device,args)
    if digest(args.policy) != meta['sha256']:
        raise ValueError('Source changed while training')
    raw = torch.load(args.policy,weights_only=True,map_location='cpu')
    params = dict(epochs=args.epochs,batch=args.batch,lr=args.lr,adp=args.adp,seed=args.seed)
    raw.update(schema=policy.schema,model=policy.cpu().eval().state_dict())
    if args.farmers:
        raw.update(landlord_sha256=meta['sha256'],farmer_rows=len(data['h']),farmer_training=params)
        path = args.out/'team.pt'
    else:
        raw.update(base_sha256=meta['sha256'],landlord_rows=len(data['h']),landlord_training=params)
        path = args.out/'landlord.pt'
    _atomic_torch_save(raw,path)
    saved, result = load_policy(path,torch.device('cpu'))
    source, _ = load_policy(args.policy,torch.device('cpu'))
    if any(not torch.equal(v,saved.state_dict()[k]) for k,v in source.state_dict().items()):
        raise ValueError('Frozen base policy changed')
    report = dict(source=meta,output=result,params=params,history=history,shards=shards,
                  offset=manifest['offset'],teachers=manifest['teachers'])
    if args.farmers:
        report['groups'] = GROUPS
    (args.out/'summary.json').write_text(json.dumps(report, indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
