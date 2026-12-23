"""Fit paired settlement teachers, then distill out-of-fold predictions to a smaller student."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ddz.eval.assets import digest
from ddz.nn.response import ResponseNet, actor_key, features, restore, stake
from ddz.train.arena import load_policy


def read(root, info, device):
    batches = []
    seen = set()
    for i, row in enumerate(info['shards']):
        path = root/f'{i:04d}.pt'
        if digest(path) != row['sha256'] or digest(path.with_suffix('.jsonl')) != row['log']:
            raise ValueError('Damaged response data')
        data = torch.load(path, map_location='cpu', weights_only=True)
        seeds = set(data['seed'].tolist())
        if info.get('evaluation') or not all(1 << 62 <= s < 1 << 63 for s in seeds):
            raise ValueError('Evaluation deals cannot be used for training')
        if seen.intersection(seeds):
            raise ValueError('Repeated deal across shards')
        seen.update(seeds)
        b = {k: v.to(device) for k, v in data.items()}
        pub = b['public']
        unit = stake(pub)
        y = b['payout']/unit[:, None]
        if (not (pub[:, 3] & pub[:, 15]).all() or pub[:, 22].any() or not b['move'][:, 15].all()
                or not torch.isfinite(y).all() or (y.abs() < 1).any() or (y != y.round()).any()):
            raise ValueError('Expected completed landlord follow settlements')
        x = features(*(b[k] for k in ('h', 'cards', 'public', 'move', 'gap')))
        batches.append((x, y, unit, b['gap'], pub[:, 35:38].sum(1) >= 2,
                        pub[:, 24:26].amin(1) <= 2, torch.full_like(unit, i, dtype=torch.long)))
    return tuple(torch.cat(col) for col in zip(*batches, strict=True))


def targets(y):
    # A tied deal gives equal preference to both actions.
    return torch.cat((y, torch.sigmoid(y[:, 1:] - y[:, :1])), dim=1)


def loss(prediction, target, high, short):
    value = (prediction[:, :2]-target[:, :2]).square().mean(1)
    diff = (prediction[:, 1]-prediction[:, 0]) - (target[:, 1]-target[:, 0])
    preference = F.binary_cross_entropy_with_logits(prediction[:, 2], target[:, 2], reduction='none')
    weight = 1. + high + .5*short
    return ((value + .5*diff.square() + 2.*preference)*weight).sum()/weight.sum()


def optimize(net, x, target, high, short, train, epochs, validation=None):
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    best, history = float('inf'), []
    for epoch in range(epochs):
        net.train()
        for batch in train[torch.randperm(len(train), device=x.device)].split(512):
            value = loss(net(x[batch]), target[batch], high[batch], short[batch])
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
        net.eval()
        if validation is not None:
            ids, truth = validation
            with torch.no_grad():
                score = float(loss(net(x[ids]), truth[ids], high[ids], short[ids]))
            history.append(score)
            if score < best:
                best, checkpoint = score, deepcopy(net.state_dict())
    if validation is not None:
        net.load_state_dict(checkpoint)
    return history


@torch.no_grad()
def distill(teacher, x):
    output = teacher(x)
    return torch.cat((output[:, :2], output[:, 2:].sigmoid()), dim=1)


@torch.no_grad()
def metrics(pred, payout, unit, prior):
    rows = torch.arange(len(pred), device=pred.device)
    original = (prior > 0).long()
    choice = ((pred[:, 1] > pred[:, 0]) & (pred[:, 2] > .5)).long()
    actual = payout * unit[:, None]
    err = (pred[:, :2] - payout)*unit[:, None]
    advantage = actual[rows, choice]-actual[rows, original]
    diff = actual[:, 1]-actual[:, 0]
    decisive = diff != 0
    def accuracy(p):
        return float(((p[decisive] > 0) == (diff[decisive] > 0)).float().mean()) if decisive.any() else None
    return dict(rows=len(pred), decisive=int(decisive.sum()), policy_accuracy=accuracy(prior),
                preference_accuracy=accuracy(pred[:, 2]-.5), value_accuracy=accuracy(pred[:, 1]-pred[:, 0]),
                raw_mae=float(err.abs().mean()), gap_mae=float((err[:, 1]-err[:, 0]).abs().mean()),
                gap_rmse=float((err[:, 1]-err[:, 0]).square().mean().sqrt()),
                zero_gap_mae=float(diff.abs().mean()), standalone_gain=int(advantage.sum()),
                standalone_switches=int((choice != original).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=16)
    args = p.parse_args()
    torch.manual_seed(471)
    torch.set_num_threads(1)
    actor, source = load_policy(args.policy, torch.device('cpu'))
    info = json.loads((args.data/'manifest.json').read_text())
    if info['policy']['sha256'] != source['sha256']:
        p.error('Source actor mismatch')
    count = len(info['shards'])
    if count < 4 or args.epochs < 1:
        p.error('Need two teacher folds and separate validation and test shards')
    args.out.mkdir(parents=True, exist_ok=False)
    x, y, unit, prior, high, short, shard = read(args.data, info, args.device)
    held = max(1, count//8)
    train = shard < count-2*held
    valid = (shard >= count-2*held) & (shard < count-held)
    test = shard >= count-held
    target = targets(y)
    soft = torch.empty_like(target)
    teachers = []
    for fold in (0, 1):
        teacher = ResponseNet(x.shape[1], 256).to(x.device)
        fit = train & (shard % 2 != fold)
        predict = train & ~fit
        optimize(teacher, x, target, high, short, torch.where(fit)[0], args.epochs//2+1)
        soft[predict] = distill(teacher, x[predict])
        teachers.append(teacher)
    # Fit only on out-of-fold estimates and actual paired payouts. Validation
    # uses hard evidence only. No evaluation shard participates in a gradient.
    soft[~train] = target[~train]
    student = ResponseNet(x.shape[1]).to(x.device)
    history = optimize(student, x, .55*target+.45*soft, high, short, torch.where(train)[0],
                       args.epochs, (valid, target))
    path = args.out/'student.pt'
    torch.save(dict(schema='ddz_response_v1', actor_key=actor_key(actor), inputs=x.shape[1],
                    model=student.state_dict(), source=source['sha256']), path)
    loaded = restore(path, actor).to(x.device)
    report = dict(source=source, training_rows=int(train.sum()), high_rows=int((train & high).sum()),
                  validation_rows=int(valid.sum()), test_rows=int(test.sum()), held_shards=held,
                  validation_loss=history, best_epoch=history.index(min(history))+1, sha256=digest(path))
    for name, mask in [('valid', valid), ('test', test), ('test_high', test & high)]:
        stats = {}
        if mask.any():
            student_pred = distill(loaded, x[mask])
            teacher_pred = torch.stack([distill(net, x[mask]) for net in teachers]).mean(0)
            for label, pred in [('student', student_pred), ('teacher', teacher_pred)]:
                stats[label] = metrics(pred, y[mask], unit[mask], prior[mask])
        report[name] = stats
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == '__main__':
    main()
