"""Train the P6 capacity pair side by side on a single stream of teacher decisions."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from ddz.eval.assets import digest
from ddz.nn.model import load_arch_config
from ddz.train import distill as kd
from ddz.train.arena import load_policy
from ddz.train.checkpoint import _atomic_torch_save, save_policy_only


# Alternate teacher self-play and external games. All three external agents
# also appear in an independent, equally weighted validation set.
SCHEDULE = (None, 'douzero-adp', None, 'douzero-wp') * 3 + (None, 'douzero-adp', None, 'perfectdou')


@torch.no_grad()
def validate(student, batches):
    """FP32 agreement with the teacher, broken down by phase and seat."""
    model = student.model.eval()
    scores = []
    for b in batches:
        pi, belief, value, logits = kd.losses(model, b)
        n = len(b.picks)
        maxima = logits.new_full((n,), -torch.inf).scatter_reduce_(0, b.owner, logits, 'amax')
        ids = torch.arange(len(logits), device=logits.device)
        choices = torch.full_like(b.picks, len(ids)).scatter_reduce_(
            0, b.owner, torch.where(logits == maxima[b.owner], ids, len(ids)), 'amin')
        correct = choices == b.picks
        role = b.obs.public[:, [15, 17, 16]].bool() & b.obs.public[:, 3:4].bool()
        groups = torch.cat((~b.obs.public[:, 3:4].bool(), role), 1)
        scores.append(torch.cat((torch.stack((pi, belief, value)) * n,
                                 groups.sum(0), (correct[:, None] & groups).sum(0))))
    model.train()
    data = torch.stack(scores).sum(0).cpu().numpy()
    counts = data[3:7]
    if not np.isfinite(data).all() or not np.all(counts > 0):
        raise RuntimeError('Incomplete or nonfinite validation')
    return dict(loss=(data[:3] / counts.sum()).tolist(),
                agreement=dict(zip(('bid', *kd.ROLES), (data[7:] / counts).tolist())),
                play=float(data[8:].sum() / counts[1:].sum()))


def rate(progress, peak):
    if progress < .04:
        return peak * (.1 + .9 * progress / .04)
    return peak * (.05 + .475 * (1 + math.cos(math.pi * (progress - .04) / .96)))


def export(students, folder, blocks):
    result = {}
    for name, s in students.items():
        path = folder / name / 'policy.pt'
        save_policy_only(path, s.model.export_policy(), kd.RULE, blocks, s.rows)
        actor, meta = load_policy(path, torch.device('cpu'))
        for key, value in actor.state_dict().items():
            if not torch.isfinite(value).all() or not torch.equal(value, s.model.state_dict()[key].cpu()):
                raise RuntimeError('Student export mismatch')
        # Keep the separate training-only head for subsequent PPO initialization.
        _atomic_torch_save(dict(policy=meta['sha256'], critic=s.model.critic_head.state_dict()),
                           path.with_name('critic.pt'))
        result[name] = dict(sha256=meta['sha256'], rows=s.rows, steps=s.steps)
    return result


def train(args, teacher, identity, device, stack):
    folder = args.out
    if not args.resume:
        folder.mkdir(parents=True, exist_ok=False)
    search = kd.search_examples(args.labels, identity, device)
    others = {name: stack.enter_context(kd.opponent(name, device)) for name in kd.OPPONENTS}
    others[None] = None
    plan = dict(rule=kd.RULE, teacher=identity, search=digest(args.labels / 'search.json'),
                arch={a: asdict(load_arch_config(a)) for a in kd.ARCHES},
                sources={k: v.meta for k, v in others.items() if v is not None},
                schedule=SCHEDULE, init=args.seed, blocks=args.blocks, tables=args.tables,
                epochs=args.epochs, batch=args.batch, lr=args.lr, valid_tables_per_opponent=args.valid,
                code=[digest(Path(f)) for f in (__file__, kd.__file__)])
    manifest = json.dumps(plan, indent=2, sort_keys=True, allow_nan=False)
    students = {}
    for arch in kd.ARCHES:
        torch.manual_seed(args.seed)
        students[arch] = kd.Student(arch, device, args.lr)
    state = folder / 'resume.pt'
    block, total, fingerprint = 0, 0, ''
    if args.resume:
        if (folder / 'plan.json').read_text() != manifest:
            raise ValueError('Training protocol changed')
        saved = torch.load(state, map_location='cpu', weights_only=True)
        block, total, fingerprint = saved['block'], saved['total'], saved['fingerprint']
        for name, s in students.items():
            data = saved[name]
            s.model.load_state_dict(data['model'])
            s.optimizer.load_state_dict(data['optimizer'])
            s.rows, s.steps = data['rows'], data['steps']
        del saved, data
    else:
        (folder / 'plan.json').write_text(manifest)
    valid = []
    for j, name in enumerate(kd.OPPONENTS):
        raw = kd.collect(teacher, others[name], 'validation', j * args.valid, args.valid, device)
        valid.extend(kd.minibatches(raw, args.batch, np.random.default_rng(j), device))
    print('Validation decisions', sum(len(b.picks) for b in valid), 'verified changes', len(search[2]), flush=True)
    start = time.perf_counter()
    with (folder / 'metrics.jsonl').open('a') as log:
        for k in range(block, args.blocks):
            name = SCHEDULE[k % len(SCHEDULE)]
            raw = kd.collect(teacher, others[name], 'train', k * args.tables, args.tables, device)
            rng = np.random.default_rng([args.seed, k])
            lr = rate(k / args.blocks, args.lr)
            total += int((np.diff(raw['offsets']) > 1).sum())
            hashed = sha256(fingerprint.encode())
            for field in ('episode_ids', 'seats', 'picks', 'logits', 'targets'):
                hashed.update(raw[field].tobytes())
            fingerprint = hashed.hexdigest()
            losses = {a: [] for a in kd.ARCHES}
            for epoch in range(args.epochs):
                for i, batch in enumerate(kd.minibatches(raw, args.batch, rng, device)):
                    extra = search if k % 8 == 0 and epoch == 0 and i == 0 else None
                    for a, s in students.items():
                        losses[a].append(s.update(batch, lr, extra))
            del raw
            if any(s.rows != total * args.epochs for s in students.values()):
                raise RuntimeError('Unequal data exposure')
            event = dict(block=k+1, opponent=name, lr=lr, decisions=total, fingerprint=fingerprint,
                         loss={a: torch.stack(v).mean(0).tolist() for a, v in losses.items()})
            if (k+1) % 16 == 0 or k+1 in (1, args.blocks):
                event['validation'] = {a: validate(s, valid) for a, s in students.items()}
                event['peak_gib'] = torch.cuda.max_memory_reserved() / 2**30
                print('Validation', {a: round(t['play'], 4) for a, t in event['validation'].items()}, flush=True)
            event['seconds'] = time.perf_counter() - start
            print(json.dumps(event, allow_nan=False), file=log, flush=True)
            if (k+1) % 4 == 0 or k+1 == 1:
                print(f"{k+1}/{args.blocks} blocks, {total:,} decisions, {event['seconds']:.1f}s", flush=True)
            if (k+1) % 32 == 0 and k+1 < args.blocks:
                snapshot = {a: dict(model=s.model.state_dict(), optimizer=s.optimizer.state_dict(),
                                    rows=s.rows, steps=s.steps) for a, s in students.items()}
                _atomic_torch_save(dict(block=k+1, total=total, fingerprint=fingerprint, **snapshot), state)
    result = dict(last=event, students=export(students, folder, args.blocks))
    (folder / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    state.unlink(missing_ok=True)
    print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--labels', type=Path, help='Precomputed verified targets. Omit to generate labels only.')
    p.add_argument('--per-opponent', type=int, default=96)
    p.add_argument('--blocks', type=int, default=256)
    p.add_argument('--tables', type=int, default=3072)
    p.add_argument('--valid', type=int, default=384)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--lr', type=float, default=.0006)
    p.add_argument('--seed', type=int, default=6101)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if min(args.blocks, args.tables, args.valid, args.epochs, args.batch) <= 0 or not 0 < args.lr < 1:
        p.error('Invalid training budget')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    device = torch.device('cuda')
    teacher, meta = load_policy(args.teacher, device)
    if meta['trained_rule'] != kd.RULE:
        p.error('Expected classic_rob_v1 teacher')
    teacher.requires_grad_(False)
    if args.labels is None:
        kd.search_labels(teacher, meta['sha256'], args.out, args.per_opponent)
    else:
        with ExitStack() as stack:
            train(args, teacher, meta['sha256'], device, stack)


if __name__ == '__main__':
    main()
