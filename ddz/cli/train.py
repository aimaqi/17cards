from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import signal
import time
from typing import Sequence

import psutil
import torch
from torch.utils.tensorboard import SummaryWriter
import yaml

from ddz.bots import HeuristicBot
from ddz.env.rules import load_rule_spec
from ddz.nn.model import Model, load_arch_config
from ddz.obs.schema import encoder_hash
from ddz.train.checkpoint import load_checkpoint, save_checkpoint, save_policy_only
from ddz.train.collector import Collector
from ddz.train.eval_fast import evaluate_paired_vs_bot
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner, LearnerConfig


def train_main(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)

    with Path(args.config).open("r", encoding="utf-8") as f:
        hw = yaml.safe_load(f)

    rule = load_rule_spec(args.rule)
    arch_cfg = load_arch_config(args.arch)
    if args.play_head:
        arch_cfg = replace(arch_cfg, play_head=args.play_head)
    if args.history:
        arch_cfg = replace(arch_cfg, history_id=args.history)

    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save run manifest for reproducibility (SPEC Section 7.1)
    manifest = {
        "rule_id": rule.rule_id,
        "client_match_status": rule.client_match_status,
        "arch_profile": arch_cfg.arch_profile,
        "play_head": arch_cfg.play_head,
        "history_id": arch_cfg.history_id,
        "encoder_hash": encoder_hash(),
        "device": str(device),
        "hw_config": hw,
        "seed": args.seed,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    torch.manual_seed(args.seed)
    model = Model(arch_cfg)
    pcounts = model.count_parameters()

    use_compile = bool(hw.get("compile", False)) and not bool(getattr(args, "no_compile", False))
    learner_cfg = LearnerConfig(
        score_scale=rule.score_scale,
        entropy_coef=float(args.entropy_coef if args.entropy_coef is not None else rule.entropy_coef),
        value_loss_coef=float(hw["value_loss_coef"]),
        belief_loss_coef=float(hw["belief_loss_coef"]),
        clip_eps=float(hw["clip_eps"]),
        kl_stop=float(hw["kl_stop"]),
        adv_clip=float(args.adv_clip if args.adv_clip is not None else hw["adv_clip"]),
        adv_rms_ema=float(hw["adv_rms_ema"]),
        ppo_epochs=int(hw["ppo_epochs"]),
        minibatch_states=int(hw["minibatch_states"]),
        microbatch_max_states=int(hw["microbatch_max_states"]),
        microbatch_max_actions=int(hw["microbatch_max_actions"]),
        lr=float(args.lr if args.lr is not None else hw["lr"]),
        weight_decay=float(hw["weight_decay"]),
        grad_clip_norm=float(hw["grad_clip_norm"]),
        use_bf16=(hw.get("precision", "bf16") == "bf16"),
        use_compile=use_compile,
    )
    learner = Learner(model=model, cfg=learner_cfg, device=device, seed=args.seed + 1)

    num_threads = int(args.threads or hw["num_threads"])
    envs_per_thread = int(args.envs_per_thread or hw["envs_per_thread"])
    collector = Collector(
        num_threads=num_threads,
        envs_per_thread=envs_per_thread,
        pin_cores=bool(hw.get("pin_ccd0", True)),
        device=device,
        use_bf16=learner_cfg.use_bf16,
        use_compile=use_compile,
        seed=args.seed + 2,
    )
    league = LeaguePool(
        device=device,
        max_recent_anchors=8,
        snapshot_interval=int(args.snapshot_interval),
        active_anchors_per_gen=int(hw.get("active_anchors_per_gen", 2)),
        seed=args.seed + 3,
    )

    generation = 0
    next_episode_id = 1
    total_rows = 0
    total_episodes = 0
    episodes_per_gen = int(args.episodes_per_gen or hw["episodes_per_gen_init"])
    target_rows_min = int(hw["target_rows_min"])
    target_rows_max = int(hw["target_rows_max"])
    best_eval_score = float("-inf")

    if args.resume:
        ckpt = load_checkpoint(Path(args.resume), learner, load_optimizer=True)
        for pg in learner.optimizer.param_groups:
            pg["lr"] = learner_cfg.lr
        generation = int(ckpt["generation"])
        next_episode_id = int(ckpt["next_episode_id"])
        total_rows = int(ckpt["total_rows"])
        total_episodes = int(ckpt["total_episodes"])
        episodes_per_gen = int(ckpt.get("episodes_per_gen", episodes_per_gen))
        best_eval_score = float(ckpt.get("extra", {}).get("best_eval_score", best_eval_score))
        print(f"[Resume] Loaded {args.resume} at gen={generation}, total_rows={total_rows:,}")
    elif args.init:
        # Stage 1 -> Stage 2 transfer: load weights, zero-init bid head output (SPEC Section 7)
        ckpt = torch.load(str(args.init), map_location=device, weights_only=False)
        learner.model.load_state_dict(ckpt.get("model", ckpt), strict=False)
        if args.zero_init_bid:
            learner.model.bid_head.zero_init_output()
        print(f"[Init] Warm-started from {args.init} (zero_init_bid={args.zero_init_bid})")

    # Register initial anchor in league
    league.add_anchor(learner.publish(), generation=generation)

    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    metrics_path = run_dir / "metrics.jsonl"
    heuristic_eval_bot = HeuristicBot(seed=99999)

    stop_requested = False

    def _handle_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[Signal {signum}] Finishing current generation and saving atomic checkpoint...", flush=True)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    print("=" * 84)
    print(
        f"DDZ Self-Play Training | run={run_dir} | rule={rule.rule_id} | "
        f"arch={arch_cfg.arch_profile} ({pcounts['total']:,}/{pcounts['deploy']:,}) | device={device}"
    )
    print(
        f"EnvPool={num_threads}x{envs_per_thread} | compile={learner.use_compile} | "
        f"c_rule={rule.score_scale} | redeal={rule.redeal_target} | "
        f"adv_clip={learner_cfg.adv_clip} | target_rows=[{target_rows_min},{target_rows_max}]"
    )
    print("=" * 84, flush=True)

    t_run_start = time.perf_counter()
    last_ckpt_time = t_run_start
    redeal_zero_bootstrap = rule.redeal_target == "zero_bootstrap"

    # Initial gen-0 baseline evaluation vs HeuristicBot
    if args.eval_interval > 0 and generation == 0:
        ev0 = evaluate_paired_vs_bot(
            learner.publish(), heuristic_eval_bot, device, rule_id=rule.rule_id, num_seeds=args.eval_seeds
        )
        print(
            f"[Eval gen=0 vs HeuristicBot] paired_diff={ev0.mean_diff:+.2f} "
            f"[{ev0.ci_low:+.2f}, {ev0.ci_high:+.2f}] | win={ev0.win_rate_a*100:.1f}% "
            f"| landlord={ev0.landlord_rate_a*100:.1f}%",
            flush=True,
        )
        writer.add_scalar("eval/vs_heuristic_diff", ev0.mean_diff, 0)
        writer.add_scalar("eval/vs_heuristic_win", ev0.win_rate_a, 0)

    while not stop_requested:
        if args.max_gens > 0 and generation >= args.max_gens:
            break
        if args.max_hours > 0 and (time.perf_counter() - t_run_start) >= args.max_hours * 3600.0:
            break

        gen_t0 = time.perf_counter()
        generation += 1

        # Optional backbone freeze for first N generations during Stage 1 -> Stage 2 transfer
        learner.set_backbone_frozen(generation <= args.freeze_backbone_gens)

        # 1. Publish frozen generation behavior policy & collect complete episodes
        current_policy = learner.publish()
        policy_map = league.build_policy_map(current_policy)
        plan, next_episode_id = league.build_generation_plan(
            episodes_per_gen, rule.rule_id, next_episode_id
        )
        batch, cstats = collector.collect(
            plan=plan,
            policies=policy_map,
            full_history=arch_cfg.uses_gru,
            hist_cap=16,
            redeal_zero_bootstrap=redeal_zero_bootstrap,
        )

        # 2. MC-PPO update
        tstats = learner.update(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gen_wall = time.perf_counter() - gen_t0

        total_rows += cstats.num_rows
        total_episodes += cstats.num_episodes
        rows_per_s = cstats.num_rows / max(1e-6, gen_wall)
        dec_per_s = cstats.total_decisions_all_seats / max(1e-6, gen_wall)

        # Adapt NEXT generation's episode count to stay inside [8192, 16384] valid rows (SPEC 4.2)
        if cstats.num_episodes > 0 and cstats.num_rows > 0:
            rows_per_ep = cstats.num_rows / cstats.num_episodes
            target_mid = 0.5 * (target_rows_min + target_rows_max)
            if cstats.num_rows < target_rows_min or cstats.num_rows > target_rows_max:
                new_eps = int(round(target_mid / max(1.0, rows_per_ep)))
                episodes_per_gen = max(64, min(4096, new_eps))

        # Add league anchor snapshot on schedule (also at gen 10 so pool activates early)
        if generation == 10 or (generation % league.snapshot_interval == 0):
            pid = league.add_anchor(learner.publish(), generation=generation)
            print(f"  [League] Added frozen anchor pid={pid} at gen={generation} (pool_size={len(league.recent_anchors)})", flush=True)

        rss_gib = psutil.Process().memory_info().rss / (1024**3)
        vram_gib = torch.cuda.memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

        # Console log
        kl_tag = " [KL-STOP]" if tstats.kl_early_stopped else ""
        print(
            f"gen={generation:5d} | rows={cstats.num_rows:5d} ({total_rows/1e6:6.2f}M) | "
            f"{rows_per_s:6.0f} row/s ({dec_per_s:6.0f} dec/s) | "
            f"L_pi={tstats.loss_pi:+.4f} L_v={tstats.loss_v:.3f} L_b={tstats.loss_b:.3f} "
            f"ent={tstats.entropy:.3f} kl={tstats.approx_kl:.4f}{kl_tag} | "
            f"rms={tstats.adv_rms:.2f} aclip={tstats.adv_clip_frac*100:.1f}% gnorm={tstats.grad_norm_pre:.2f} | "
            f"redeal={cstats.total_redeals} bomb={cstats.total_bombs} | "
            f"VRAM={vram_gib:.2f}G RSS={rss_gib:.2f}G",
            flush=True,
        )

        # TensorBoard & JSONL logging
        rec = {
            "gen": generation,
            "wall_total_s": time.perf_counter() - t_run_start,
            "gen_wall_s": gen_wall,
            "rows": cstats.num_rows,
            "total_rows": total_rows,
            "episodes": cstats.num_episodes,
            "total_episodes": total_episodes,
            "rows_per_s": rows_per_s,
            "dec_per_s": dec_per_s,
            "collect_s": cstats.wall_s,
            "old_v_s": tstats.old_v_s,
            "update_s": tstats.update_s,
            "loss_pi": tstats.loss_pi,
            "loss_v": tstats.loss_v,
            "loss_b": tstats.loss_b,
            "entropy": tstats.entropy,
            "approx_kl": tstats.approx_kl,
            "ppo_clip_frac": tstats.ppo_clip_frac,
            "adv_clip_frac": tstats.adv_clip_frac,
            "adv_rms": tstats.adv_rms,
            "grad_norm_pre": tstats.grad_norm_pre,
            "opt_steps": tstats.opt_steps,
            "kl_early_stopped": tstats.kl_early_stopped,
            "redeals": cstats.total_redeals,
            "springs": cstats.total_springs,
            "bombs": cstats.total_bombs,
            "rockets": cstats.total_rockets,
            "vram_gib": vram_gib,
            "rss_gib": rss_gib,
        }
        for k in (
            "rows_per_s", "dec_per_s", "loss_pi", "loss_v", "loss_b",
            "entropy", "approx_kl", "adv_rms", "adv_clip_frac", "grad_norm_pre",
        ):
            writer.add_scalar(f"train/{k}", rec[k], generation)

        # Periodic paired evaluation vs HeuristicBot
        if args.eval_interval > 0 and (generation % args.eval_interval == 0):
            ev = evaluate_paired_vs_bot(
                learner.publish(), heuristic_eval_bot, device,
                rule_id=rule.rule_id, num_seeds=args.eval_seeds,
            )
            rec["eval_vs_heuristic_diff"] = ev.mean_diff
            rec["eval_vs_heuristic_ci"] = [ev.ci_low, ev.ci_high]
            rec["eval_vs_heuristic_win"] = ev.win_rate_a
            writer.add_scalar("eval/vs_heuristic_diff", ev.mean_diff, generation)
            writer.add_scalar("eval/vs_heuristic_win", ev.win_rate_a, generation)
            writer.add_scalar("eval/vs_heuristic_landlord_rate", ev.landlord_rate_a, generation)
            star = ""
            if ev.mean_diff > best_eval_score:
                best_eval_score = ev.mean_diff
                save_policy_only(run_dir / "champion.pt", learner.publish(), rule.rule_id, generation, total_rows)
                star = " ★ NEW CHAMPION"
            print(
                f"  [Eval gen={generation} vs HeuristicBot] paired_diff={ev.mean_diff:+.2f} "
                f"[{ev.ci_low:+.2f}, {ev.ci_high:+.2f}] | win={ev.win_rate_a*100:.1f}% "
                f"| landlord={ev.landlord_rate_a*100:.1f}%{star}",
                flush=True,
            )

        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        # Atomic checkpoint save on interval or every 30 minutes wall clock (SPEC Section 4.2)
        now = time.perf_counter()
        if (generation % args.save_interval == 0) or (now - last_ckpt_time >= 1800.0):
            save_checkpoint(
                run_dir / "ckpt_latest.pt",
                learner, rule.rule_id, generation, next_episode_id,
                total_rows, total_episodes, episodes_per_gen,
                extra={"best_eval_score": best_eval_score},
            )
            save_policy_only(
                run_dir / "policy_latest.pt",
                learner.publish(), rule.rule_id, generation, total_rows,
            )
            last_ckpt_time = now

        # Permanent milestone policy archive (independent of frequent overwrite saves)
        if args.archive_interval > 0 and (generation % args.archive_interval == 0):
            save_policy_only(
                run_dir / f"policy_gen{generation:06d}.pt",
                learner.publish(), rule.rule_id, generation, total_rows,
            )

    # Final atomic save on exit
    save_checkpoint(
        run_dir / "ckpt_latest.pt",
        learner, rule.rule_id, generation, next_episode_id,
        total_rows, total_episodes, episodes_per_gen,
        extra={"best_eval_score": best_eval_score},
    )
    save_policy_only(
        run_dir / "policy_latest.pt",
        learner.publish(), rule.rule_id, generation, total_rows,
    )
    writer.close()
    print(f"[Done] Saved final checkpoint at gen={generation}, total_rows={total_rows:,} -> {run_dir}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DDZ SPEC v1.2 MC-PPO self-play trainer")
    parser.add_argument("--config", type=str, default="configs/local_5080.yaml")
    parser.add_argument("--rule", choices=["classic_rob_v1", "dz_fixed_v1"], default="classic_rob_v1")
    parser.add_argument("--arch", choices=["large_v1", "small_v1"], default="large_v1")
    parser.add_argument("--play-head", type=str, default=None)
    parser.add_argument("--history", type=str, default=None)
    parser.add_argument("--run-dir", type=str, default="runs/classic_large_v1")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--envs-per-thread", type=int, default=0)
    parser.add_argument("--episodes-per-gen", type=int, default=0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--adv-clip", type=float, default=None)
    parser.add_argument("--snapshot-interval", type=int, default=50)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument(
        "--archive-interval",
        type=int,
        default=2000,
        help="Generations between permanent policy_genXXXXXX.pt archives (0 = disable)",
    )
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-seeds", type=int, default=30)
    parser.add_argument("--freeze-backbone-gens", type=int, default=0)
    parser.add_argument("--zero-init-bid", action="store_true")
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max-gens", type=int, default=0, help="0 = run indefinitely until stopped")
    parser.add_argument("--max-hours", type=float, default=0.0, help="0 = no time limit")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile fusion")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    train_main(args)


if __name__ == "__main__":
    main()
