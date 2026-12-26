"""Full-network PPO from a P6 policy/critic pair against real, frozen opponents."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import math
from pathlib import Path
import signal
import time

import numpy as np
import torch
import yaml

from ddz import _ddz_cpp
from ddz.env.rules import load_rule_spec
from ddz.eval.assets import digest
from ddz.nn.model import Model
from ddz.train import arena
from ddz.train.checkpoint import load_checkpoint, save_checkpoint, save_policy_only
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan
from ddz.train.distill import OPPONENTS, RULE, opponent
from ddz.train.league import deal_seed
from ddz.train.learner import Learner, LearnerConfig


# One opponent per mixed generation amortizes inference over many tables.
# Each 12-generation cycle has four pure generations and eight half-mixed ones.
ROTATION = ('self', 'perfectdou', 'self', 'douzero-adp', 'p5-139533', 'p6-1',
            'self', 'perfectdou', 'self', 'douzero-wp', 'p5-157241', 'p5-3')
OFFSET = 1 << 59


def initialize(folder):
    policy, meta = arena.load_policy(folder / 'policy.pt', torch.device('cpu'))
    value = torch.load(folder / 'critic.pt', map_location='cpu', weights_only=True)
    if (policy.cfg.arch_profile != 'unified_v1' or meta['trained_rule'] != RULE
            or value['policy'] != meta['sha256'] or meta['schema'] != 'ddz_policy_v1.2'):
        raise ValueError('Expected a matching unified_v1 policy and critic for classic_rob_v1')
    model = Model(policy.cfg)
    model.load_state_dict({**policy.state_dict(),
                           **{'critic_head.' + k: v for k, v in value['critic'].items()}}, strict=True)
    if not all(p.requires_grad and torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Expected finite, fully trainable initialization')
    return model, policy, meta


def schedule(generation, tables):
    """Assign seats before dealing. Cover all focal seats and both sides equally."""
    if generation < 1 or tables <= 0 or tables % 12:
        raise ValueError('Positive generation and a multiple of 12 tables required')
    start = (generation - 1) * tables
    if start + tables > OFFSET:
        raise ValueError('Exhausted P6 PPO training seeds')
    name = ROTATION[(generation - 1) % len(ROTATION)]
    plan = []
    for i in range(tables):
        seats = [0, 0, 0]
        if name != 'self' and i < tables // 2:
            seats = [int((s == i % 3) == bool(i % 2)) for s in range(3)]
        plan.append(_ddz_cpp.EpisodeSpec(start+i+1, deal_seed(4242, OFFSET+start+i), RULE, seats))
    return name, plan


class MixedCollector(Collector):
    """Keep the on-policy sampler intact. PID 1 uses the public arena adapter."""

    @torch.inference_mode()
    def _infer_policy_batch_gpu(self, policy, pid, b):
        if pid == 0:
            return super()._infer_policy_batch_gpu(policy, pid, b)
        if self.incremental_gru or pid != 1:
            raise ValueError('Arena opponents require full public history')
        picks = arena.greedy(policy, b, self.device, bf16=False, shared_bid=False)
        # EnvPool replays only PID 0 for learning. Opponent logp is never used.
        return torch.from_numpy(picks).to(self.device), torch.zeros(len(picks), device=self.device)

    def games(self, current, other, plan):
        self.incremental_gru = other is None
        policies = {0: current}
        if other is not None:
            policies[1] = other
        batch, stats = self.collect(plan, policies, full_history=True)
        if stats.num_episodes != len(plan) or stats.num_liveness_faults:
            raise RuntimeError('Incomplete generation')
        return batch, stats


def load_opponents(stack, args, origin, identity, device):
    players = {'self': None, 'p6-1': origin.to(device).eval().requires_grad_(False)}
    sources = {'p6-1': identity}
    for name, path in [('p5-3', args.p53), ('p5-139533', args.champ139533), ('p5-157241', args.champ157241)]:
        agent, meta = arena.load_policy(path, device)
        if meta['trained_rule'] != RULE:
            raise ValueError(f'Wrong rules for {name}')
        players[name] = agent.requires_grad_(False)
        sources[name] = meta
    for name in OPPONENTS:
        agent = stack.enter_context(opponent(name, device))
        players[name] = agent
        sources[name] = agent.meta
    return players, sources


def collect_stats(episodes, mixed):
    """Audit the actual lineups and count current-player farmer partnerships."""
    frozen = pairs = solo = 0
    for row in episodes:
        seats = row['seat_policy']
        n = sum(seats)
        frozen += n
        pairs += n == 1 and seats[row['landlord']] == 1
        solo += n == 2
    if frozen != (3 * len(episodes) // 4 if mixed else 0) or solo != (len(episodes) // 4 if mixed else 0):
        raise RuntimeError('Unexpected opponent exposure')
    return dict(frozen_seats=frozen, current_farmer_pairs=pairs)


def run(args, stack):
    device = torch.device('cuda')
    torch.set_num_threads(1)
    torch.manual_seed(6201)
    torch.cuda.set_per_process_memory_fraction(min(.76, torch.cuda.get_per_process_memory_fraction()))
    hw = yaml.safe_load(args.config.read_text())
    rule = load_rule_spec(RULE)
    model, origin, identity = initialize(args.start)
    cfg = LearnerConfig(
        score_scale=rule.score_scale, entropy_coef=rule.entropy_coef, lr=args.lr, kl_stop=.015,
        **{k: hw[k] for k in ('ppo_epochs', 'minibatch_states', 'microbatch_max_states',
                              'microbatch_max_actions', 'weight_decay', 'grad_clip_norm', 'clip_eps',
                              'adv_rms_ema', 'adv_clip', 'value_loss_coef', 'belief_loss_coef')})
    learner = Learner(model, cfg, device, seed=6201)
    training = TrainingPlan(0, args.lr, args.final_lr, args.decay, cfg.kl_stop, cfg.adv_clip, mask_value=True)
    learner.configure_plan(training)
    collector = MixedCollector(num_threads=hw['num_threads'], envs_per_thread=hw['envs_per_thread'],
                               pin_cores=hw['pin_ccd0'], device=device, seed=6202)
    torch.set_float32_matmul_precision('highest')
    players, sources = load_opponents(stack, args, origin, identity, device)
    tables = int(hw['episodes_per_gen_init'])
    protocol = dict(rule=asdict(rule), cfg=asdict(cfg), plan=asdict(training), schedule=ROTATION,
                    tables=tables, offset=OFFSET, hardware=hw, parameters=model.count_parameters(),
                    sources=sources, critic=digest(args.start / 'critic.pt'), torch=str(torch.__version__),
                    engine=digest(Path(_ddz_cpp.__file__)), code=digest(Path(__file__)))
    manifest = json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False)
    folder = args.out
    latest = folder / 'resume.pt'
    metrics = folder / 'metrics.jsonl'
    generation = total_rows = steps = 0
    elapsed = 0.
    if args.resume:
        if (folder / 'plan.json').read_text() != manifest:
            raise ValueError('PPO protocol or opponents changed')
        saved = load_checkpoint(latest, learner, rule_id=RULE)
        generation, total_rows = saved['generation'], saved['total_rows']
        extra = saved['extra']
        if extra['plan'] != digest(folder / 'plan.json') or saved['total_episodes'] != generation * tables:
            raise ValueError('Checkpoint and training run mismatch')
        elapsed, steps = extra['seconds'], extra['steps']
        collector.sample_gen.set_state(extra['sample_rng'])
        # An interrupted generation can leave uncommitted records after the checkpoint.
        with metrics.open('r+b') as f:
            if f.seek(0, 2) < extra['log_bytes']:
                raise ValueError('Incomplete training log')
            f.truncate(extra['log_bytes'])
        del saved
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / 'plan.json').write_text(manifest)
    budget = args.hours * 3600
    log = stack.enter_context(metrics.open('ab'))
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        previous = signal.signal(sig, stop)
        stack.callback(signal.signal, sig, previous)

    def save():
        count = generation * tables
        save_checkpoint(latest, learner, RULE, generation, count+1, total_rows, count, tables,
                        extra=dict(plan=digest(folder / 'plan.json'), seconds=elapsed, steps=steps,
                                   sample_rng=collector.sample_gen.get_state(), log_bytes=log.tell()))
        save_policy_only(folder / 'policy.pt', learner.publish(), RULE, generation, total_rows)
        print(f'Saved generation {generation} after {elapsed:.1f} training seconds', flush=True)

    print(f'Start at generation {generation}, {model.count_parameters()["total"]:,} trainable parameters, '
          f'{tables} tables per generation, budget {budget:.0f}s', flush=True)
    last_save = elapsed
    while elapsed < budget and not stopping:
        started = time.perf_counter()
        generation += 1
        name, plan = schedule(generation, tables)
        other = players[name]
        batch, stats = collector.games(learner.publish(), other, plan)
        exposure = collect_stats(collector.pool.episode_results(include_actions=False), other is not None)
        result = learner.update(batch, generation=generation)
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - started
        total_rows += stats.num_rows
        steps += result.opt_steps
        event = dict(generation=generation, opponent=name, seconds=elapsed, rows=stats.num_rows,
                     total_rows=total_rows, updated=result.updated_rows, steps=result.opt_steps,
                     lr=training.rate(generation), loss=result.loss_total, kl=result.approx_kl,
                     kl_stop=result.kl_early_stopped, entropy=result.entropy, value=result.loss_v,
                     grad=result.grad_norm_pre, peak_gib=torch.cuda.max_memory_reserved() / 2**30,
                     **exposure)
        log.write((json.dumps(event, allow_nan=False) + '\n').encode())
        log.flush()
        if generation <= len(ROTATION) or generation % 100 == 0:
            print(f'{generation} {name} {elapsed:.1f}s {total_rows:,} rows {steps} steps '
                  f'kl={result.approx_kl:.5f} ent={result.entropy:.4f}', flush=True)
        if elapsed - last_save >= 1800 and elapsed < budget and not stopping:
            save()
            last_save = elapsed
        del batch
    save()
    if elapsed < budget:
        raise SystemExit(130)
    policy, info = arena.load_policy(folder / 'policy.pt', torch.device('cpu'))
    initial, _, _ = initialize(args.start)
    changed = [k for k, v in model.named_parameters() if not torch.equal(v.cpu(), initial.state_dict()[k])]
    if (len(changed) != len(list(model.parameters())) or any(not torch.isfinite(p).all() for p in model.parameters())
            or any(not torch.equal(v, model.state_dict()[k].cpu()) for k, v in policy.state_dict().items())):
        raise RuntimeError('Incomplete training or policy export')
    summary = dict(policy=info, seconds=elapsed, generations=generation, episodes=generation*tables,
                   total_rows=total_rows, steps=steps, changed_tensors=len(changed), metrics=digest(metrics))
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', type=Path, default=Path('runs/p6-1/pair/unified_v1'))
    p.add_argument('--p53', type=Path, required=True)
    p.add_argument('--champ139533', type=Path, default=Path('runs/p5-2/p5-139533/policy_latest.pt'))
    p.add_argument('--champ157241', type=Path, default=Path('runs/p5-4/p5-157241/policy_latest.pt'))
    p.add_argument('--config', type=Path, default=Path('configs/local_5080.yaml'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--hours', type=float, default=6.)
    p.add_argument('--lr', type=float, default=2.e-5)
    p.add_argument('--final-lr', type=float, default=5.e-6)
    p.add_argument('--decay', type=int, default=8500)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0:
        p.error('Expected positive training hours')
    with ExitStack() as stack:
        run(args, stack)


if __name__ == '__main__':
    main()
