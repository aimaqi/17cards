"""Score P4-7 on unseen paired replays, then test proposed covers against P4-4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz.cli.bench_search import finish, replay
from ddz.cli.fit_payoff import distill, metrics
from ddz.env.types import Action
from ddz.eval.assets import digest
from ddz.nn.response import features, stake
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.defense import is_defensive
from ddz.train.arena import DEV_BASE, load_policy, statistics


def candidates(b, pred):
    """Identify opportunities without examining the original hidden deal or result."""
    keep = ((b['gap'] <= 0) & (b['public'][:, 35:38].sum(1) >= 2)
            & (pred[:, 2] > .5) & (pred[:, 1] > pred[:, 0]))
    for i in torch.where(keep)[0].tolist():
        if is_defensive(b['cards'][i, 0].numpy(), Action.from_array(b['move'][i].numpy())):
            yield i


def evaluate(row, engines, pure):
    base = row['base']
    seed, prefix = base['seed'], base['picks'][:row['pos']]
    env = replay(seed, prefix)
    seat, = env.pending()
    view, legal = env.observe(seat), env.legal(seat)
    if seat != env.landlord or base['picks'][row['pos']] != 0:
        raise ValueError('Expected a landlord pass')
    out = dict(seed=seed, pos=row['pos'], cover=row['cover'])
    for key, worker in engines.items():
        result = worker.analyze(view, legal, rng=np.random.default_rng([471, seed]))
        if result.mode != 'landlord_paths':
            raise RuntimeError(f'Incomplete {key} search: {result.mode}')
        r = result.payoff_report
        out[key] = dict(index=legal.index(result.action), proposal=bool(r and r.proposal),
                        credit=r.credit if r else 0., ms=result.elapsed_ms,
                        confirmed=result.batches_completed == 2)
    # Adjudicate only after both actions are fixed.
    actual = {0: base['reward'][seat], row['cover']: row['alternative']['reward'][seat]}
    for key in engines:
        idx = out[key]['index']
        if idx not in actual:
            actual[idx] = finish(seed, prefix, legal[idx], pure)
        out[key]['score'] = actual[idx]
    out.update(passed=actual[0], covered=actual[row['cover']])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    info = json.loads((args.data/'manifest.json').read_text())
    actor, meta = load_policy(args.policy, torch.device(args.device))
    if not info.get('evaluation') or info['policy']['sha256'] != meta['sha256']:
        p.error('Use a separate evaluation archive made with the same champion')
    engines = {n: SearchPolicy(actor, load_search_profile(n), device=args.device)
               for n in ('landlord4', 'landlord7')}
    for worker in engines.values():
        worker.warmup()
    pure = SearchPolicy(actor, load_search_profile('none'), device=args.device)
    pure.use_bf16 = False
    args.out.mkdir(parents=True, exist_ok=False)
    rows, batches, seen = [], [], set()
    with (args.out/'checks.jsonl').open('x') as f:
        for i, shard in enumerate(info['shards']):
            path = args.data/f'{i:04}.pt'
            log = path.with_suffix('.jsonl')
            if digest(path) != shard['sha256'] or digest(log) != shard['log']:
                raise ValueError('Invalid evaluation archive')
            b = torch.load(path, map_location='cpu', weights_only=True)
            if min(b['seed'].tolist()) < DEV_BASE:
                raise ValueError('Training seed in evaluation archive')
            x = features(*(b[k] for k in ('h', 'cards', 'public', 'move', 'gap')))
            pred = distill(engines['landlord7'].payoff, x.to(args.device)).cpu()
            unit = stake(b['public'])
            batches.append((pred, b['payout']/unit[:, None], unit, b['gap'],
                            b['public'][:, 35:38].sum(1) >= 2))
            lines = log.read_text().splitlines()
            for j in candidates(b, pred):
                row = json.loads(lines[j])
                seed = row['base']['seed']
                if seed in seen:
                    continue
                seen.add(seed)
                result = evaluate(row, engines, pure)
                rows.append(result)
                print(json.dumps(result, allow_nan=False), file=f, flush=True)
            print(i+1, len(rows), flush=True)
    pred, y, unit, gap, high = [torch.cat(col) for col in zip(*batches, strict=True)]
    report = dict(policy=meta, offset=info['offset'], all=metrics(pred, y, unit, gap),
                  high=metrics(pred[high], y[high], unit[high], gap[high]), opportunities=len(rows))
    for name in engines:
        report[name] = dict(checks=sum(r[name]['confirmed'] for r in rows),
                            takes=sum(r[name]['index'] != 0 for r in rows),
                            points=sum(r[name]['score'] for r in rows),
                            wins=sum(r[name]['score'] > 0 for r in rows))
    diff = [r['landlord7']['score'] - r['landlord4']['score'] for r in rows]
    report.update(changed=sum(r['landlord7']['index'] != r['landlord4']['index'] for r in rows),
                  diff=statistics(diff, 2000) if len(rows) >= 2 else None)
    (args.out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == '__main__':
    main()
