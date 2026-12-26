"""Measure live watchdog latency and CUDA actor throughput on the same public positions."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from ddz.cli.bench_search import RULE, replay
from ddz.env.types import ActorBatch, CSR, Phase
from ddz.eval.assets import digest
from ddz.nn.model import Model, load_arch_config
from ddz.obs.encoder import Encoder
from ddz.search.deadline import load_search_profile
from ddz.search.watchdog import TimedSearch
from ddz.train.arena import DEV_BASE, load_policy


def public_positions(path):
    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        seed = row['seed']
        if not DEV_BASE <= seed < DEV_BASE + 2**62 or seed in seen:
            raise ValueError('Expected distinct development seeds')
        seen.add(seed)
        env = replay(seed, row['prefix'])
        seat, = env.pending()
        legal = env.legal(seat)
        if env.phase != Phase.PLAY or len(legal) < 2:
            raise ValueError('Expected a discretionary play')
        yield env.observe(seat), legal


def latency(actor, cases, profile, output):
    rows = []
    with TimedSearch(actor, profile, 'cuda') as engine:
        engine.analyze(*cases[0], rng=np.random.default_rng([124078, 9000]))
        for i, (view, legal) in enumerate(cases):
            rng = np.random.default_rng([124078, i])
            start = time.perf_counter_ns()
            d = engine.analyze(view, legal, rng=rng)
            ms = (time.perf_counter_ns() - start) / 1e6
            if engine.error or d.action not in legal:
                raise RuntimeError(engine.error or 'Illegal action')
            row = dict(index=i, ms=ms, mode=d.mode, worlds=d.worlds_completed,
                       discarded=d.discarded_batches, legal=len(legal),
                       remaining=int(view.public[23:26].sum()), role=int(view.public[15:18].argmax()))
            print(json.dumps(row), file=output, flush=True)
            rows.append(row)
    times = np.array([r['ms'] for r in rows])
    return dict(n=len(rows), modes=Counter(r['mode'] for r in rows),
                decisions_s=1000 / times.mean(), late=int((times >= profile.hard_deadline_ms).sum()),
                fallback=sum(r['mode'].startswith('fallback') for r in rows),
                discarded=sum(r['discarded'] for r in rows),
                full_rollouts=sum(r['mode'] == 'rollout' and r['worlds'] == profile.max_worlds for r in rows),
                ms_p50_p95_p99_max=np.percentile(times, [50, 95, 99, 100]).tolist())


@torch.inference_mode()
def throughput(actor, cases, iterations=128):
    """GPU-resident batch, including history and legal-action scoring, excluding search."""
    actor = actor.cuda()
    views, actions = zip(*cases)
    encoder = Encoder()
    obs = ActorBatch(**{k: v.cuda() for k, v in vars(encoder.actor(views)).items()})
    legal = CSR(**{k: v.cuda() for k, v in vars(encoder.actions(actions)).items()})
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for _ in range(8):
            logits = actor.act_logits(obs, legal)
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite actor scores')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(iterations):
            actor.act_logits(obs, legal)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return dict(batch=len(cases), actions=len(legal.rec), iterations=iterations,
                rows_s=len(cases) * iterations / elapsed, peak_mib=torch.cuda.max_memory_allocated() / 2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--policy', type=Path)
    source.add_argument('--random-arch', help='Untrained performance control only')
    parser.add_argument('--positions', type=Path, default=Path('tests/fixtures/latency_classic_rob_v1.jsonl'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    cases = list(public_positions(args.positions))
    if not cases:
        parser.error('Empty positions file')
    if args.policy:
        actor, meta = load_policy(args.policy, torch.device('cpu'))
        if meta['trained_rule'] != RULE:
            parser.error('Incompatible rule')
        source_id = meta['sha256']
    else:
        actor = Model(load_arch_config(args.random_arch)).export_policy()
        source_id = f'random/{args.random_arch}/2026'
    profile = load_search_profile('adaptive3')
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'latency.jsonl').open('x') as output:
        stats = latency(actor, cases, profile, output)
    result = dict(source=source_id, profile=profile.profile_hash(), positions=digest(args.positions),
                  parameters=sum(p.numel() for p in actor.parameters()), search=stats,
                  actor=throughput(actor, cases), torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.out / 'summary.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
