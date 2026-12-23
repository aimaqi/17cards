"""Diagnose one sampled change per deal on a play model's validation rotation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz.cli.fit_cooperation import read, restore, split
from ddz.eval.assets import digest
from ddz.nn.cooperation import LANDLORD_GROUPS
from ddz.nn.farmers import GROUPS
from ddz.nn.holding import Holdings
from ddz.train.champion import atomic_json
from ddz.train.cooperation import predict
from ddz.train.paired_data import load_shard, take


def first_swaps(deals, pos, use, scores=None):
    """Index the earliest *sampled* change per deal. Do not add overlapping rollouts."""
    active = np.flatnonzero(use)
    if not len(active):
        return active
    # At a re-lead the deployed policy takes the largest preference among
    # all alternatives. Preserve the original rank order for exact ties.
    keys = (pos[active], deals[active])
    if scores is not None:
        keys = (-scores[active], *keys)
    order = active[np.lexsort(keys)]
    return order[np.r_[True, np.diff(deals[order]) != 0]]


def stats(p, target):
    counts = p.sum(2)
    return dict(brier=float((p-target).square().mean()),
                rank_mae=float((counts-target.sum(2)).abs().mean()),
                size_mae=float((counts.sum(1)-target.sum((1,2))).abs().mean()))


def control_stats(trick, data):
    """Separate the next leader from immediate game endings and multiplier risk."""
    labels = data['trick']
    next_seat = labels[:, :, 0].long()
    chance = trick[:, :, :6].softmax(-1)
    lead = next_seat.remainder(3) == 0
    held = chance[:, :, 0]+chance[:, :, 3]
    further = data['raw'].abs() > data['unit'][:, None] * (1+(data['pair'][:, :, 15] >= 13).float())
    results = dict(leader_or_finish_accuracy=float((chance.argmax(2) == next_seat).float().mean()))
    events = [('control_or_win', held, lead),
              ('uncontested', trick[:, :, 6].sigmoid(), labels[:, :, 1]),
              ('next_exit', trick[:, :, 7].sigmoid(), labels[:, :, 2]),
              ('further_multiplier', trick[:, :, 8].sigmoid(), further)]
    if trick.shape[-1] == 13:
        value = data['raw']/data['unit'][:,None]
        events.extend([('consecutive', trick[:, :, 9].sigmoid(), labels[:, :, 3]),
                       ('counter_bomb', trick[:, :, 10].sigmoid(), labels[:, :, 4]),
                       ('large_loss', trick[:, :, 11].sigmoid(), value <= -2),
                       ('large_gain', trick[:, :, 12].sigmoid(), value >= 2)])
    for name, p, actual in events:
        results[name] = dict(predicted=float(p.mean()), observed=float(actual.float().mean()),
                             brier=float((p-actual.float()).square().mean()))
    return results


@torch.inference_mode()
def inference(net, data, batch):
    prefs, estimated, neutral, predicted = [], [], [], []
    device = data['h'].device
    uniform = Holdings().to(device)
    for lo in range(0, len(data['h']), batch):
        b = take(data, slice(lo, lo+batch))
        z, _, _, pred, trick = predict(net, b, report=True)
        if trick is not None:
            predicted.append(trick)
        cards, public = b['cards'], b['public']
        p = pred[..., 1:].flip(2).cumsum(2).flip(2) if net.conditional else pred.sigmoid()
        if net.landlord:
            known = torch.zeros_like(cards[:, 4])
        else:
            played = torch.where(public[:,16:17].bool(), cards[:, 2], cards[:, 3])
            known = (cards[:, 4].int()-played.int()).clamp_min(0)
        size = (public[:, 24] if net.landlord else
                torch.where(public[:, 16].bool(), public[:, 24], public[:, 25]))
        counts = uniform.distribute(z.new_zeros((len(z), 15, 5)), cards[:, 6], known, size)
        prefs.append(z)
        neutral.append(counts[..., 1:].flip(2).cumsum(2).flip(2))
        estimated.append(p)
    score = torch.cat(prefs)
    if not torch.isfinite(score).all():
        raise ValueError('Non-finite preference')
    target = (data['hand'].unsqueeze(-1) >= net.levels).float()
    control = control_stats(torch.cat(predicted), data) if predicted else None
    return score.cpu().numpy(), dict(model=stats(torch.cat(estimated), target),
                                     uniform=stats(torch.cat(neutral), target)), control


def diagnose(folder, path, batch, device, margins, partition='validation'):
    info = json.loads((folder/'manifest.json').read_text())
    key = digest(path)
    net, ck = restore(path, info['settings']['source'], device)
    if net.landlord != info['settings'].get('landlord', False):
        raise ValueError('Wrong role')
    evidence = json.loads((path.parent/'metrics.json').read_text())
    if evidence['sha256'] != key or ck['epoch'] != evidence['selected']:
        raise ValueError('Wrong weights or selection record')
    n = sum(len(part) for part in evidence['split'].values())
    partitions = split(info, n)
    if evidence['split'] != partitions:
        raise ValueError('Validation and training manifests differ')
    if partition not in ('validation', 'test'):
        raise ValueError('Choose an untrained partition')
    rows = partitions[partition]
    data = read(folder, rows, device, net.plans, net.landlord, net.responses is not None,
                net.control is not None, pressure=net.pressure is not None)
    records = [load_shard(folder, row) for row in rows]
    deal = torch.cat([r['deal'] for r in records]).numpy()
    pos = torch.cat([r['pos'] for r in records]).numpy()
    del records
    scores, holding, control = inference(net, data, batch)
    diff = (data['raw'][:, 1]-data['raw'][:, 0]).cpu().numpy()
    scale = data['unit'].cpu().numpy()
    win = (data['raw'] > 0).int().cpu().numpy()
    wins = win[:, 1]-win[:, 0]
    phase = data['group'].cpu().numpy()
    kinds = data['pair'][:, :, 15].cpu().numpy()
    names = LANDLORD_GROUPS if net.landlord else GROUPS
    groups = dict(all=np.ones(len(diff), dtype=bool), take=kinds[:, 0] == 0, pass_move=kinds[:, 1] == 0,
                  bomb=(kinds >= 13).any(1), high=scale >= 4,
                  short=data['public'][:, 24:26].amin(1).cpu().numpy() <= 2)
    groups.update({name: phase == i for i, name in enumerate(names)})
    if ck['settings'].get('bomb_paths'):
        groups['change_bomb'] = (kinds >= 13).all(1)
        groups['multiple_bombs'] = ((data['cards'][:, 0, :13] == 4).sum(1)
                                    + data['cards'][:, 0, 13:].bool().all(1)).cpu().numpy() >= 2
    out = dict(policy=key, stage=partition, landlord=net.landlord, source=info['settings']['source'],
               deals=sum(r['deals'] for r in rows), rows=len(diff), holding=holding, control=control, margins={})
    for margin in margins:
        ix = first_swaps(deal, pos, scores > margin, scores)
        result = {}
        for name, mask in groups.items():
            subset = ix[mask[ix]]
            gain = diff[subset]
            result[name] = dict(selected=len(subset), better=int((gain>0).sum()), worse=int((gain<0).sum()),
                                total=float(gain.sum(dtype=float)), win_change=int(wins[subset].sum()),
                                unit_total=float((gain/scale[subset]).sum(dtype=float)))
        out['margins'][str(margin)] = result
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--pair', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--partition', choices=('validation', 'test'), default='validation')
    parser.add_argument('--margins', type=float, nargs='+', default=[0., .1, .2, .35, .5])
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args(argv)
    if (args.out.exists() or args.batch < 1 or min(args.margins) < 0
            or not np.isfinite(args.margins).all()):
        parser.error('Invalid margins, batch or existing report')
    torch.set_num_threads(1)
    result = diagnose(args.data, args.pair, args.batch, torch.device(args.device), args.margins,
                      args.partition)
    atomic_json(args.out, result)
    print(result['holding'])
    for name, groups in result['margins'].items():
        print(name, groups['all'])


if __name__ == '__main__':
    main()
