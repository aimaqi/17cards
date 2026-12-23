"""Fit a frozen-policy hand estimator, with disjoint deal-level validation and test."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from ddz.nn.opponent import OpponentModel, base_scores, evidence, joint_loss, log_partition


def read_shards(root, indices, device):
    batches = []
    for i in indices:
        b = {k: v.to(device) for k, v in torch.load(root/f'{i:04d}.pt', map_location='cpu',
                                                    weights_only=True).items()}
        x = evidence(*(b[k] for k in ('cards', 'public', 'hist', 'mask', 'beta')))
        u = b['cards'][:, 6]
        y = b['label']
        if (y > u).any() or not torch.equal(y.sum(1), b['public'][:, 24]):
            raise ValueError('Invalid training labels')
        high = b['public'][:, 35:38].sum(1) >= 2
        lead = b['public'][:, 22].bool() & (b['public'][:, 26] > 0)
        batches.append((x, base_scores(u, b['beta'], .9), y, u, high, lead))
    return tuple(torch.cat(col) for col in zip(*batches, strict=True))


def report(scores, label, unseen, high, lead):
    # Differentiate the partition function to get exact rank marginals.
    scores = scores.detach().requires_grad_(True)
    z = log_partition(scores, label.sum(1))
    probs, = torch.autograd.grad(z.sum(), scores)
    nll = (z.detach() - scores.detach().gather(2, label.long().unsqueeze(-1)).sum((1, 2)))
    k = torch.arange(5, device=label.device)
    result = {}
    for name, mask in [('all', torch.ones_like(high)), ('high', high), ('high_lead', high & lead)]:
        if not mask.any():
            continue
        stats = dict(positions=int(mask.sum()), nll=float(nll[mask].mean()))
        for m, key in ((1, 'presence'), (2, 'pair'), (4, 'quad')):
            eligible = mask[:, None] & (unseen >= m)
            if not eligible.any():
                continue
            prob1 = probs[:, :, m:].sum(2)
            prob2 = (probs * (k+m <= unseen[:, :, None])).sum(2)
            err = (prob1-(label >= m).float()).square() + (prob2-(unseen-label >= m).float()).square()
            stats[key+'_brier'] = float(err[eligible].mean()/2)
        result[name] = stats
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=12)
    a = p.parse_args()
    meta = json.loads((a.data/'data.json').read_text())
    shards = meta['shards']
    held = max(1, shards//16)
    if shards <= held*2 or a.epochs < 1:
        p.error('Need separate fit, validation and test shards and at least one epoch')
    torch.manual_seed(441)
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    x, base, label, _, _, _ = read_shards(a.data, range(shards-2*held), a.device)
    vx, vb, vy, *_ = read_shards(a.data, range(shards-2*held, shards-held), a.device)
    model = OpponentModel().to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    best = float('inf')
    trace = []
    for epoch in range(a.epochs):
        model.train()
        for batch in torch.randperm(len(x), device=a.device).split(2048):
            scores = base[batch] + model(x[batch])
            loss = joint_loss(scores, label[batch]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(joint_loss(vb+model(vx), vy).mean())
        trace.append(val)
        print(epoch+1, 'validation NLL', val, flush=True)
        if val < best:
            best, checkpoint = val, deepcopy(model.state_dict())
    if not best < float(joint_loss(vb, vy).mean()):
        raise RuntimeError('Validation did not improve on frozen P4-3')
    model.load_state_dict(checkpoint)
    tx, tb, ty, u, high, lead = read_shards(a.data, range(shards-held, shards), a.device)
    with torch.no_grad():
        scores = tb + model(tx)
    stats = dict(source=meta, fit_deals=(shards-2*held)*meta['batch'], validation_deals=held*meta['batch'],
                 test_deals=held*meta['batch'], validation_nll=trace,
                 before=report(tb, ty, u, high, lead), after=report(scores, ty, u, high, lead))
    (a.out/'metrics.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
    torch.save(dict(schema='farmer_counts_v1', policy=meta['policy']['sha256'],
                    model=model.cpu().state_dict()), a.out/'opponent.pt')
    print(stats['before'], stats['after'])


if __name__ == '__main__':
    main()
