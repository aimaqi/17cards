"""Offline search distillation. Only the play head is updated, never the source checkpoint."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ddz.nn.export import SPECIALIST_SCHEMAS
from ddz.cli.bench_focus import paired_gaps
from ddz.cli.bench_search import policy_traces, positions
from ddz.env.types import ActorBatch, CSR
from ddz.obs.csr import segment_log_softmax
from ddz.obs.encoder import Encoder
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.endgame import should_use_endgame
from ddz.train.arena import load_policy
from ddz.train.checkpoint import save_policy_only
from ddz.train.league import deal_seed


def training_seeds(offset, count):
    # Keep independent of development, blind and existing self-play episodes.
    if offset < 0 or count < 1 or offset + count > 1 << 48:
        raise ValueError('Invalid distillation episode range')
    return [deal_seed(4242, (1 << 50) + offset + i) for i in range(count)]


def confirmed(gaps):
    """Require a positive independent mean exceeding one paired standard error."""
    x = np.asarray(gaps, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Invalid paired scores')
    return bool(x.mean() > x.std(ddof=1)/np.sqrt(len(x)))


def label(row, teacher):
    states = [(pos, v, a) for pos, v, a in positions(row) if not should_use_endgame(v)]
    if not states:
        raise ValueError('No eligible play')
    seed = row['seed']
    pos, view, legal = states[np.random.default_rng([11, seed]).integers(len(states))]
    d = teacher.analyze(view, legal, rng=np.random.default_rng([37, seed]))
    prior = row['picks'][pos]  # actual FP32 greedy move on this public prefix
    choice = legal.index(d.action)
    record = dict(seed=seed, prefix=row['picks'][:pos], prior=prior, choice=choice,
                  mode=d.mode, worlds=d.worlds_completed, accepted=False)
    # An aborted batch or a precision-only change is not a teacher label.
    if (d.mode == 'rollout' and d.worlds_completed == teacher.profile.max_worlds
            and d.switched_from_prior and legal[prior] == d.candidates[0].action):
        gaps = paired_gaps(view, legal, [legal[prior], d.action], teacher,
                           teacher.profile, seed, batches=1)
        record.update(accepted=confirmed(gaps), check_mean=float(gaps.mean()),
                      check_se=float(gaps.std(ddof=1)/np.sqrt(len(gaps))))
    return view, legal, record


def fit(actor, examples, device, epochs, lr):
    """Blend accepted hard labels with frozen full-legal distributions, retaining other rows."""
    if not any(r['accepted'] for _, _, r in examples):
        raise ValueError('No confirmed changes. No student was exported.')
    actor.requires_grad_(False)
    actor.play_head.requires_grad_(True)
    params = list(actor.play_head.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    encoder = Encoder()
    batches = []
    for start in range(0, len(examples), 64):
        views, legal, records = zip(*examples[start:start+64])
        b = encoder.actor(views, full_history=actor.cfg.uses_gru)
        obs = ActorBatch(*(t.to(device) for t in (b.cards, b.public, b.hist, b.mask)))
        a = encoder.actions(legal)
        actions = CSR(a.rec.to(device), a.offsets.to(device))
        with torch.no_grad():
            h = actor.encode(obs)
            logp = segment_log_softmax(actor.act_logits(obs, actions), actions.offsets)
            target = logp.exp()
            for i, r in enumerate(records):
                if not r['accepted']:
                    continue
                lo, hi = int(a.offsets[i]), int(a.offsets[i+1])
                if not 0 <= r['choice'] < hi-lo or r['choice'] == r['prior']:
                    raise ValueError('Invalid search target')
                target[lo:hi] *= .5
                target[lo + r['choice']] += .5
            batches.append((h, obs.cards, actions, target))
    losses = []
    for step in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for h, cards, actions, target in batches:
            logits = actor._logits_from_h(h, cards, actions)
            logp = segment_log_softmax(logits, actions.offsets)
            loss = -(target * logp).sum()/len(examples)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite distillation loss')
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(total)
    if not all(torch.isfinite(p).all() for p in params):
        raise FloatingPointError('Nonfinite student')
    return losses


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=256)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--epochs', type=int, default=4)
    args = p.parse_args(argv)
    if args.epochs < 1 or not 0 < args.lr < 1:
        p.error('Invalid optimizer settings')
    seeds = training_seeds(args.offset, args.count)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    actor, meta = load_policy(args.policy, device)
    if meta['schema'] in SPECIALIST_SCHEMAS:
        p.error('Use a base policy for play-head distillation')
    if meta['trained_rule'] != 'classic_rob_v1':
        p.error('Requires classic_rob_v1')
    profile = load_search_profile('adaptive3')
    teacher = SearchPolicy(actor, profile, device=device)
    teacher.warmup()
    args.out.mkdir(parents=True, exist_ok=False)
    examples = []
    with (args.out/'labels.jsonl').open('x') as f:
        for row in policy_traces(actor, device, seeds):
            case = label(row, teacher)
            examples.append(case)
            print(json.dumps(case[-1], allow_nan=False), file=f, flush=True)
            if len(examples)%32 == 0:
                print(len(examples), 'positions, accepted', sum(x[-1]['accepted'] for x in examples))
    student, source = load_policy(args.policy, device)
    if source['sha256'] != meta['sha256']:
        raise ValueError('Source changed during search')
    losses = fit(student, examples, device, args.epochs, args.lr)
    save_policy_only(args.out/'student.pt', student, meta['trained_rule'], meta['generation'], meta['total_rows'])
    saved, result = load_policy(args.out/'student.pt', device)
    modified = [k for k,v in actor.state_dict().items() if not torch.equal(v, saved.state_dict()[k])]
    if not modified or any(not k.startswith('play_head.') for k in modified):
        raise RuntimeError('Unexpected student changes')
    records = [row for _, _, row in examples]
    report = dict(teacher=meta, profile=asdict(profile), student=result, count=len(records),
                  offset=args.offset, checked=sum('check_mean' in r for r in records),
                  accepted=sum(r['accepted'] for r in records), modified=modified,
                  lr=args.lr, losses=losses)
    (args.out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
