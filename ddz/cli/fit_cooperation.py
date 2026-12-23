"""Train a public play decision model on matched two-move continuations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from ddz.train.paired_data import read_rows, take
from ddz.cli.cooperation_data import SCHEMA, SOURCE
from ddz.eval.assets import digest
from ddz.nn.cooperation import PairNet
from ddz.train.champion import atomic_json
from ddz.train.checkpoint import _atomic_torch_save
from ddz.train.cooperation import examples, loss, metrics, path_batches, path_groups, predict, trick_outcomes

MODEL = 'ddz_farmer_pair_v1'
LANDLORD_MODEL = 'ddz_landlord_pair_v1'


def split(info, limit):
    cfg = info['settings']
    width = len(cfg['lineup'])
    size = cfg['batch']*cfg['blocks']
    if cfg['schema'] != SCHEMA or not 3*width <= limit <= len(info['shards']):
        raise ValueError('Need one full lineup rotation in each split')
    rows = info['shards'][:limit]
    for i,s in enumerate(rows):
        if (s['file'] != f'{i:05d}.pt' or s['start'] != cfg['offset']+i*size or s['deals'] != size
                or [s['lineup'],s['auction']] != cfg['lineup'][i%width]):
            raise ValueError('Overlapping or misaligned deal ranges')
    return dict(validation=rows[:width], test=rows[width:2*width], train=rows[2*width:])


def replay_events(shard, pool, landlord, batch=2048):
    """Recover public plays for older shards. Replay strictly before the fork."""
    from ddz import _ddz_cpp
    from ddz.cli.cooperation_data import RULE, training_seed
    from ddz.nn.evidence import recent_plays
    events = []
    for lo in range(0, len(shard['deal']), batch):
        part = slice(lo, lo+batch)
        specs = [_ddz_cpp.EpisodeSpec(i, training_seed(d, landlord), RULE, [0]*3)
                 for i, d in enumerate(shard['deal'][part].tolist())]
        prefix = [row[:p].tolist() for row, p in zip(shard['traces'][part, 0],
                                                       shard['pos'][part].tolist(), strict=True)]
        pool.reset_prefixes(specs, prefix)
        b, = pool.gather_batches(True, 16)
        if any(not torch.equal(torch.from_numpy(b[k]), shard[k][part]) for k in ('public', 'cards')):
            raise ValueError('Wrong public state when reconstructing history')
        events.append(recent_plays(torch.from_numpy(b['hist']), torch.from_numpy(b['mask'])))
    return torch.cat(events)


def counter_bombs(shard, pair, pool, batch=2048):
    """Replay the two seats after a landlord play. Never infer bombs from action indices."""
    from ddz import _ddz_cpp
    from ddz.cli.cooperation_data import RULE, training_seed
    traces, pos = shard['traces'].numpy(), shard['pos'].numpy()
    result = np.zeros(pair.shape[:2], np.uint8)
    rows, arms = np.where(pair[:, :, 15].numpy() != 0)
    deals = shard['deal'].numpy()
    for lo in range(0, len(rows), batch):
        ii, jj = rows[lo:lo+batch], arms[lo:lo+batch]
        specs = [_ddz_cpp.EpisodeSpec(i, training_seed(int(deals[k]), True), RULE, [0]*3)
                 for i, k in enumerate(ii)]
        pool.reset_prefixes(specs, [traces[k, arm, :pos[k]+1].tolist()
                                    for k, arm in zip(ii, jj, strict=True)])
        for step in (1, 2):
            if pool.is_done():
                break
            b, = pool.gather_batches(False, 1)
            slots = b['slot_ids']
            i, j = ii[slots], jj[slots]
            moves = traces[i, j, pos[i]+step].astype(np.int32)
            if ((moves < 0).any() or (moves >= np.diff(b['offsets'])).any()
                    or b['public'][:, 22].any() or b['public'][:, 15].any()):
                raise ValueError('Invalid response on a pressure branch')
            result[i, j] |= b['legal_rec'][b['offsets'][:-1]+moves, 15] >= 13
            if step == 1:
                pool.step_batches(slots, b['seats'], moves, np.zeros(len(slots), np.float32))
    return torch.from_numpy(result)


def read(folder, shards, device, plans=False, landlord=False, evidence=False, control=False,
         *, rank_paths=None, pressure=False, bomb_paths=False):
    pool = None

    def prepare(shard):
        nonlocal pool
        b = examples(shard, landlord)
        if rank_paths is not None:
            from ddz.cli.audit_cooperation import verify_paths
            verify_paths({k: v.numpy() for k, v in shard.items()}, rank_paths, bomb_paths=bomb_paths)
            b['rank'] = shard['choice_rank']
        if control:
            b['trick'] = trick_outcomes(shard, b['pair'], consecutive=pressure)
            if pressure:
                if pool is None:
                    from ddz import _ddz_cpp
                    pool = _ddz_cpp.EnvPool(8, 256, False)
                counter = counter_bombs(shard, b['pair'], pool)
                b['trick'] = torch.cat((b['trick'], counter.unsqueeze(-1)), 2)
        if plans:
            from ddz.nn.plans import plan_hands
            b['plan'] = plan_hands(b['cards'][:, :1] - b['pair'][:, :, :15]).to(torch.int16)
        if evidence:
            if 'events' in shard:
                b['events'] = shard['events']
            else:
                if pool is None:
                    from ddz import _ddz_cpp
                    pool = _ddz_cpp.EnvPool(8, 256, False)
                b['events'] = replay_events(shard, pool, landlord)
        return b

    return read_rows(folder, shards, device, prepare)


@torch.inference_mode()
def forecast(net, b, batch):
    net.eval()
    scores = torch.cat([predict(net,take(b,slice(i,i+batch)))[0] for i in range(0,len(b['h']),batch)])
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite preference')
    return scores


def restore(path, expected, device):
    ck = torch.load(path, weights_only=True, map_location='cpu')
    if ck['schema'] not in (MODEL, LANDLORD_MODEL) or ck['source']!=expected:
        raise ValueError('Wrong frozen actor or pair model')
    net=PairNet(ck['trunk_dim'], plans=ck['settings'].get('plans', False),
                conditional=ck['settings'].get('conditional', False),
                evidence=ck['settings'].get('evidence', False),
                control=ck['settings'].get('control', False),
                pressure=ck['settings'].get('pressure', False),
                regain_only=ck['settings'].get('regain_paths', False),
                width=ck['settings'].get('width', 2),
                landlord=ck['schema'] == LANDLORD_MODEL)
    net.load_state_dict(ck['model'],strict=True)
    if not all(torch.isfinite(x).all() for x in net.parameters()):
        raise ValueError('Invalid pair model')
    return net.to(device).eval().requires_grad_(False),ck


def initialize(net, path, source, partitions):
    """Reuse a trained two-move scorer on disjoint, wider rollout data."""
    key = digest(path)
    parent, ck = restore(path, source, torch.device('cpu'))
    report = json.loads((path.parent/'metrics.json').read_text())
    if (not net.landlord or not parent.landlord or parent.width > net.width
            or report['sha256'] != key or report['source'] != source
            or report['selected'] != ck['epoch'] or digest(path) != key):
        raise ValueError('Wrong landlord initialization or training record')
    if ck['settings'].get('initial'):
        raise ValueError('Need the original teacher split to check the deal ranges')
    old = [r for group in report['split'].values() for r in group]
    new = [r for group in partitions.values() for r in group]
    if any(a['start'] < b['start']+b['deals'] and b['start'] < a['start']+a['deals']
           for a in old for b in new):
        raise ValueError('Teacher and new deal ranges overlap')
    weights = parent.state_dict()
    if net.pressure is not None and parent.pressure is None:
        weights.update({k: v for k, v in net.state_dict().items()
                        if k.startswith(('pressure.', 'pressure_out.'))})
    net.load_state_dict(weights, strict=True)
    return dict(sha256=key, path=str(path), epoch=ck['epoch'], width=parent.width)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--policy',type=Path,default=SOURCE)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--shards',type=int)
    parser.add_argument('--batch',type=int,default=4096)
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--power',type=float,default=.25)
    parser.add_argument('--seed',type=int,default=52001)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--plans', action='store_true')
    parser.add_argument('--conditional', action='store_true', help='Condition both unseen hands on public counts')
    parser.add_argument('--evidence', action='store_true', help='Learn from earlier public passes and responses')
    parser.add_argument('--control', action='store_true', help='Predict the next lead, exits and multiplier changes')
    parser.add_argument('--pressure', action='store_true', help='Train counter-bomb, repeated initiative and payout risk')
    parser.add_argument('--risk-lr', type=float, default=1., help='LR multiplier for a new pressure head, initialized to training prevalences when >1')
    parser.add_argument('--regain-weight', type=float, default=1., help='Relative weight of landlord re-leads')
    parser.add_argument('--initial', type=Path, help='Initialize from a landlord pair model on disjoint deals')
    parser.add_argument('--rank-paths', action='store_true',
                        help='Also rank every pair of challengers from the same re-lead')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args(argv)
    if args.evidence and not args.conditional:
        parser.error('--evidence requires --conditional')
    info=json.loads((args.data/'manifest.json').read_text())
    n=args.shards if args.shards is not None else len(info['shards'])
    partitions=split(info,n)
    source=info['settings']['source']
    width = info['settings'].get('width', 2)
    bomb_paths = info['settings'].get('bomb_paths', False)
    if bomb_paths and not args.rank_paths:
        parser.error('Bomb responses require --rank-paths')
    if args.pressure and not (args.control and (info['settings'].get('pressure') or bomb_paths)):
        parser.error('Pressure training requires --control and pressure data')
    if not 1 <= args.risk_lr <= 30 or (args.risk_lr != 1 and not args.pressure):
        parser.error('Choose a pressure head learning rate multiplier in [1, 30]')
    if args.rank_paths and (not (info['settings'].get('regain_paths') or bomb_paths) or args.batch < width-1):
        parser.error('Ranking needs complete decision groups and a batch large enough for one root')
    if (source!=digest(args.policy) or min(args.batch,args.epochs)<1 or not 0<args.lr<1
            or not 0<=args.power<=1):
        parser.error('Invalid policy or learning settings')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=False)
    device=torch.device(args.device)
    start=time.monotonic()
    landlord = info['settings'].get('landlord', False)
    if not 0 < args.regain_weight <= 10 or (not landlord and args.regain_weight != 1):
        parser.error('Expected a landlord regain weight in (0,10] or 1 for farmers')
    valid=read(args.data,partitions['validation'],device,args.plans,landlord,args.evidence)
    train=read(args.data,partitions['train'],device,args.plans,landlord,args.evidence,args.control,
               rank_paths=width if args.rank_paths else None, pressure=args.pressure, bomb_paths=bomb_paths)
    groups = path_groups(train.pop('rank'), width) if args.rank_paths else None
    dim=train['h'].size(1)
    rows=len(train['h'])
    net=PairNet(dim, plans=args.plans, landlord=landlord, conditional=args.conditional, width=width,
                evidence=args.evidence, control=args.control, pressure=args.pressure,
                regain_only=info['settings'].get('regain_paths', False)).to(device)
    initial = initialize(net, args.initial, source, partitions) if args.initial else None
    if args.risk_lr > 1:
        value = train['raw']/train['unit'][:,None]
        rates = torch.cat((train['trick'][:, :, 3:], (value <= -2)[:, :, None],
                           (value >= 2)[:, :, None]), 2).float().mean((0, 1))
        with torch.no_grad():
            net.pressure.weight.zero_()
            net.pressure.bias.copy_(torch.logit(rates, eps=1.e-5))
        params = [dict(params=[v for k, v in net.named_parameters() if not k.startswith('pressure.')]),
                  dict(params=net.pressure.parameters(), scale=args.risk_lr)]
    else:
        params = net.parameters()
    optim=torch.optim.AdamW(params,lr=args.lr,weight_decay=.005)
    cfg=dict(epochs=args.epochs,seed=args.seed,lr=args.lr,batch=args.batch,power=args.power,
             plans=args.plans,landlord=landlord,conditional=args.conditional,width=width,
             continuation=info['settings'].get('continuation'), evidence=args.evidence,
             control=args.control, regain_weight=args.regain_weight, initial=initial,
             regain_paths=info['settings'].get('regain_paths', False))
    manifest=dict(source=source,settings=cfg,split=partitions,rows=rows,epochs=[])
    if bomb_paths:
        cfg.update(bomb_paths=True, closing_sha256=info['settings']['closing_sha256'])
    if args.pressure:
        cfg['pressure'] = True
        cfg['risk_lr'] = args.risk_lr
        manifest['pressure_counts'] = dict(
            high=int((train['unit'] >= 4).sum()),
            bomb=int((train['pair'][:, :, 15] >= 13).any(1).sum()),
            counter=int(train['trick'][:, :, 4].sum()),
            regain=int((train['group'] == 1).sum()))
    if groups is not None:
        cfg['rank_paths'] = True
        sizes = (groups >= 0).long().sum(1)
        manifest.update(roots=len(groups), comparisons=int((sizes*(sizes+1)//2).sum()))
    best=float('inf')
    use_amp=device.type=='cuda' and torch.cuda.is_bf16_supported()
    print(rows,'training rows',len(valid['h']),'validation rows',round(time.monotonic()-start,2),'s',flush=True)
    for epoch in range(1,args.epochs+1):
        net.train()
        if groups is None:
            order=torch.randperm(rows,device=device)
            batches = ((ix, None) for ix in order.split(args.batch))
        else:
            batches = path_batches(groups, args.batch)
        totals=torch.zeros(6 if args.control else 4,device=device)
        lo = 0
        for ix, rivals in batches:
            p=(epoch-1+lo/rows)/args.epochs
            for group in optim.param_groups:
                group['lr']=args.lr*group.get('scale', 1.)*(.55+.45*math.cos(p*math.pi))
            lo += len(ix)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',dtype=torch.bfloat16,enabled=use_amp):
                val,stats=loss(net,take(train,ix),args.power,args.regain_weight,rivals=rivals)
            val.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            totals+=stats*len(ix)
        pred=forecast(net,valid,args.batch)
        check=metrics(valid,pred,args.power)
        summary=dict(epoch=epoch,train=(totals/rows).tolist(),validation=check,seconds=time.monotonic()-start)
        manifest['epochs'].append(summary)
        if check['log_loss']<best:
            best=check['log_loss']
            manifest['selected']=epoch
            ck=dict(schema=LANDLORD_MODEL if landlord else MODEL,source=source,trunk_dim=dim,
                    model=net.state_dict(),rows=rows,
                    epoch=epoch,settings=cfg)
            _atomic_torch_save(ck,args.out/'pair.pt')
            manifest['sha256']=digest(args.out/'pair.pt')
        atomic_json(args.out/'metrics.json',manifest)
        print(epoch, round(check['log_loss'],6),check['0.1'],round(summary['seconds'],1),'s',flush=True)
    selected,ck=restore(args.out/'pair.pt',source,device)
    if ck['epoch']!=manifest['selected'] or digest(args.policy)!=source:
        raise ValueError('Model changed while training')
    print('selected',ck['epoch'],flush=True)


if __name__=='__main__':
    main()
