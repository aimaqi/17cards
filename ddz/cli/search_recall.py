"""Audit root recall on stratified development positions with two independent rollout estimates."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from ddz.cli.bench_search import positions, traces
from ddz.search.candidates import select_root_candidates
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.train.arena import load_policy

STRATA = ('lead', 'last_card', 'partner', 'finish')


def strata(view, legal):
    public = view.public
    landlord = int(public[15:19].argmax())
    owner = int(public[19:23].argmax())
    if owner == 3 and len(legal) > 12:
        yield 'lead'
    opponents = (1, 2) if landlord == 0 else (landlord,)
    if any(public[23+s] == 1 for s in opponents):
        yield 'last_card'
    if landlord != 0 and owner in (1, 2) and owner != landlord:
        yield 'partner'
    if any(a.n == public[23] for a in legal):
        yield 'finish'


def choose_cases(rows, per_stratum):
    counts = dict.fromkeys(STRATA, 0)
    for row in rows:
        eligible = [(counts[key], pos, key, view, legal)
                    for pos, view, legal in positions(row)
                    for key in strata(view, legal) if counts[key] < per_stratum]
        if eligible:
            _, pos, key, view, legal = min(eligible, key=lambda item: item[:3])
            counts[key] += 1
            yield key, row['seed'], row['picks'][:pos], view, legal
        if min(counts.values()) == per_stratum:
            return
    raise ValueError(f'Insufficient deals for strata {counts}')


def audit(case, search, reference):
    key, seed, prefix, view, legal = case
    logits, _ = search._root_forward(view, legal)
    order = sorted(range(len(legal)), key=lambda i: (-float(logits[i]), legal[i].key))
    def evaluate(policy, stream):
        return policy.analyze(view, legal, rng=np.random.default_rng([stream, seed]))

    actual = evaluate(search, 1)
    first, second = evaluate(reference, 2), evaluate(reference, 3)
    if any(r.worlds_completed != reference.profile.max_worlds for r in (first, second)):
        raise RuntimeError('Incomplete reference')
    target = first.action
    scores = {c.action: c.mean_diff for c in second.candidates}
    recalled = {}
    for width in (4, 6, 12):
        selected = select_root_candidates(legal, logits, int(view.public[23]), width)
        recalled[f'top{width}'] = order.index(legal.index(target)) < width
        recalled[f'with_required{width}'] = target in selected.actions
    return dict(seed=seed, prefix=prefix, stratum=key, legal=len(legal),
                reference_size=len(scores), reference=legal.index(target), check=legal.index(second.action),
                choice=legal.index(actual.action), prior=order[0], mode=actual.mode,
                covered=target in {c.action for c in actual.candidates}, agreed=target == second.action,
                switched=actual.action != legal[order[0]], check_delta=scores.get(actual.action), **recalled)


def summarize(rows):
    keys = ('agreed', 'covered', 'switched', 'top4', 'top6', 'top12',
            'with_required4', 'with_required6', 'with_required12')
    checked = [r for r in rows if r['check_delta'] is not None]
    return dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in keys},
                checked=len(checked), worse=sum(r['check_delta'] < 0 for r in checked),
                covered_worse=sum(r['covered'] and r['check_delta'] < 0 for r in checked),
                mean_delta=float(np.mean([r['check_delta'] for r in checked])) if checked else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--profile', choices=('adaptive3', 'focus3'), default='adaptive3')
    p.add_argument('--per-stratum', default=12, type=int)
    args = p.parse_args(argv)
    if args.per_stratum < 1:
        p.error('Need at least one position per stratum')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    actor, meta = load_policy(args.policy, device)
    profile = load_search_profile(args.profile)
    policy = SearchPolicy(actor, profile, device=device)
    # Independent information-set continuations even in the exact solver's range.
    wide = replace(load_search_profile('adaptive3'), root_width=24, max_worlds=256, kappa=0., endgame_cards=0,
                   endgame_single_max_total=0, adaptive_batches=False, soft_budget_ms=25000,
                   stop_dispatch_ms=26000, stop_wait_ms=28000, hard_deadline_ms=30000)
    reference = SearchPolicy(actor, wide, device=device)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    games = traces(actor, device, 75_000_000, max(128, 16*args.per_stratum))
    with (args.out/'recall.jsonl').open('x') as f:
        for case in choose_cases(games, args.per_stratum):
            rows.append(audit(case, policy, reference))
            print(json.dumps(rows[-1]), file=f, flush=True)
    stats = {key: summarize([r for r in rows if r['stratum'] == key]) for key in STRATA}
    stats['all'] = summarize(rows)
    data = dict(policy=meta, profile=asdict(profile), reference=asdict(wide), stats=stats)
    (args.out/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    print(stats['all'])


if __name__ == '__main__':
    main()
