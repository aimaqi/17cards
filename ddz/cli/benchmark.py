from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Sequence

import psutil
import torch
import yaml

from ddz.env.rules import load_rule_spec
from ddz.nn.model import Model, load_arch_config
from ddz.train.collector import Collector
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner, LearnerConfig


def run_benchmark(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    cfg_path = Path(args.config)
    with cfg_path.open("r", encoding="utf-8") as f:
        hw = yaml.safe_load(f)

    rule = load_rule_spec(args.rule)
    arch_cfg = load_arch_config(args.arch)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    num_threads = int(args.threads or hw["num_threads"])
    envs_per_thread = int(args.envs_per_thread or hw["envs_per_thread"])
    episodes_per_gen = int(args.episodes or hw["episodes_per_gen_init"])
    use_compile = bool(hw.get("compile", False)) and not bool(args.no_compile)

    model = Model(arch_cfg)
    pcounts = model.count_parameters()
    learner = Learner(
        model=model,
        cfg=LearnerConfig(
            score_scale=rule.score_scale,
            entropy_coef=rule.entropy_coef,
            value_loss_coef=float(hw["value_loss_coef"]),
            belief_loss_coef=float(hw["belief_loss_coef"]),
            clip_eps=float(hw["clip_eps"]),
            kl_stop=float(hw["kl_stop"]),
            adv_clip=float(hw["adv_clip"]),
            adv_rms_ema=float(hw["adv_rms_ema"]),
            ppo_epochs=int(hw["ppo_epochs"]),
            minibatch_states=int(hw["minibatch_states"]),
            microbatch_max_states=int(hw["microbatch_max_states"]),
            microbatch_max_actions=int(hw["microbatch_max_actions"]),
            lr=float(hw["lr"]) if args.lr is None else args.lr,
            weight_decay=float(hw["weight_decay"]),
            grad_clip_norm=float(hw["grad_clip_norm"]),
            use_bf16=(hw.get("precision", "bf16") == "bf16"),
            use_compile=use_compile,
        ),
        device=device,
    )
    if args.checkpoint:
        from ddz.train.checkpoint import load_checkpoint

        load_checkpoint(Path(args.checkpoint), learner, load_optimizer=False)
    collector = Collector(
        num_threads=num_threads,
        envs_per_thread=envs_per_thread,
        pin_cores=bool(hw.get("pin_ccd0", True)),
        device=device,
        use_bf16=(hw.get("precision", "bf16") == "bf16"),
        use_compile=use_compile,
        incremental_gru=args.incremental_gru,
    )
    league = LeaguePool(
        device=device,
        max_recent_anchors=8,
        active_anchors_per_gen=int(hw.get("active_anchors_per_gen", 2)),
    )
    if args.with_league:
        # add_anchor keeps the supplied module. Allocate all eight snapshots
        # independently so the peak includes their actual resident weights.
        for g in range(8):
            league.add_anchor(learner.publish(), generation=g)

    print("=" * 74)
    print(
        f"DDZ Benchmark | arch={args.arch} ({pcounts['total']:,} train / {pcounts['deploy']:,} deploy) "
        f"| rule={args.rule} | device={device} | compile={learner.use_compile}"
    )
    print(
        f"EnvPool={num_threads} threads x {envs_per_thread} envs = {num_threads * envs_per_thread} slots "
        f"| episodes/gen={episodes_per_gen} | full_history={arch_cfg.uses_gru} | league={len(league.recent_anchors)}"
    )
    print(f"init_seed={args.seed} | incremental_gru={args.incremental_gru} | "
          f"lr={learner.cfg.lr:g} | epochs={learner.cfg.ppo_epochs} | kl_stop={learner.cfg.kl_stop:g}")
    print("=" * 74)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    next_ep = 1
    # Warmup generation (triggers torch.compile once before timed window)
    t_warm0 = time.perf_counter()
    pol = learner.publish()
    pmap = league.build_policy_map(pol)
    plan, next_ep = league.build_generation_plan(episodes_per_gen, args.rule, next_ep)
    batch, cstats = collector.collect(plan, pmap, full_history=arch_cfg.uses_gru)
    _ = learner.update(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"[Warmup] rows={cstats.num_rows}, collect={cstats.wall_s:.2f}s, total={time.perf_counter()-t_warm0:.2f}s")

    # Timed benchmark loop
    tot_rows = 0
    tot_all_dec = 0
    tot_eps = 0
    tot_actions = 0
    tot_collect_s = 0.0
    tot_gather_s = 0.0
    tot_infer_s = 0.0
    tot_step_s = 0.0
    tot_replay_s = 0.0
    tot_oldv_s = 0.0
    tot_upd_s = 0.0
    updated_rows = opt_steps = kl_stops = 0

    t_bench0 = time.perf_counter()
    gen = 0
    while True:
        gen += 1
        pol = learner.publish()
        pmap = league.build_policy_map(pol)
        plan, next_ep = league.build_generation_plan(episodes_per_gen, args.rule, next_ep)
        batch, cstats = collector.collect(plan, pmap, full_history=arch_cfg.uses_gru)
        tstats = learner.update(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()

        tot_rows += cstats.num_rows
        tot_all_dec += cstats.total_decisions_all_seats
        tot_eps += cstats.num_episodes
        tot_actions += cstats.total_actions
        tot_collect_s += cstats.wall_s
        tot_gather_s += cstats.gather_s
        tot_infer_s += cstats.infer_s
        tot_step_s += cstats.step_s
        tot_replay_s += cstats.replay_s
        tot_oldv_s += tstats.old_v_s
        tot_upd_s += tstats.update_s
        updated_rows += tstats.updated_rows
        opt_steps += tstats.opt_steps
        kl_stops += tstats.kl_early_stopped

        elapsed = time.perf_counter() - t_bench0
        if gen >= args.gens and elapsed >= args.seconds:
            break

    wall = time.perf_counter() - t_bench0
    rows_per_s = tot_rows / wall
    dec_per_s = tot_all_dec / wall
    eps_per_s = tot_eps / wall
    proc_rss_gib = psutil.Process().memory_info().rss / (1024**3)
    vram_alloc_gib = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )
    vram_res_gib = (
        torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
    )

    # SPEC Section 4.2 projection: N = q * 86400 * d * 0.8
    proj_7d = rows_per_s * 86400 * 7 * 0.8
    proj_14d = rows_per_s * 86400 * 14 * 0.8

    print("\n" + "=" * 74)
    print(f"Benchmark Summary ({gen} gens, {wall:.2f}s wall):")
    print(f"  Valid train rows/s   : {rows_per_s:,.1f}  (SPEC floor: 2,000/s -> {rows_per_s/2000:.1f}x)")
    print(f"  PPO work             : {updated_rows:,} row visits / {tot_rows:,} rows "
          f"({updated_rows/tot_rows:.3f} epochs), {opt_steps} optimizer steps, {kl_stops} KL stops")
    print(f"  All-seat decisions/s : {dec_per_s:,.1f}")
    print(f"  Complete episodes/s  : {eps_per_s:,.1f}  (avg {tot_rows/max(1,tot_eps):.1f} rows/ep, {tot_actions/max(1,tot_rows):.1f} actions/row)")
    print(
        f"  Time breakdown       : collect={tot_collect_s/wall*100:.1f}% "
        f"(gather={tot_gather_s/wall*100:.1f}% infer={tot_infer_s/wall*100:.1f}% "
        f"step={tot_step_s/wall*100:.1f}% replay={tot_replay_s/wall*100:.1f}%) | "
        f"old_v={tot_oldv_s/wall*100:.1f}% | ppo_update={tot_upd_s/wall*100:.1f}%"
    )
    print(f"  Memory peaks         : VRAM alloc={vram_alloc_gib:.2f} GiB, reserved={vram_res_gib:.2f} GiB | Host RSS={proc_rss_gib:.2f} GiB")
    print(f"  Projected rows (80%) : 7d = {proj_7d/1e9:.2f}B rows | 14d = {proj_14d/1e9:.2f}B rows")
    print("=" * 74)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DDZ 9950X3D + 5080 closed-loop throughput benchmark")
    parser.add_argument("--config", type=str, default="configs/local_5080.yaml")
    parser.add_argument("--rule", choices=["classic_rob_v1", "dz_fixed_v1"], default="classic_rob_v1")
    parser.add_argument("--arch", choices=["large_v1", "small_v1", "unified_v1_small", "unified_v1"], default="large_v1")
    parser.add_argument("--seed", type=int, help="Torch model initialization seed")
    parser.add_argument("--lr", type=float, help="Benchmark-only learning rate override")
    parser.add_argument("--incremental-gru", action="store_true", help="Cache history during collection")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--envs-per-thread", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--gens", type=int, default=5, help="Minimum timed generations")
    parser.add_argument("--seconds", type=float, default=15.0, help="Minimum timed seconds")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--with-league", action="store_true", help="Populate 8 frozen anchors to match live training")
    parser.add_argument("--checkpoint", type=str, default=None, help="Load model weights from checkpoint for realistic play lengths")
    args = parser.parse_args(argv)
    run_benchmark(args)


if __name__ == "__main__":
    main()
