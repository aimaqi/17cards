from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import file_digest, sha256
import json
import os
import struct
from pathlib import Path
import signal
import time
from typing import Sequence

import psutil
import torch
from torch.utils.tensorboard import SummaryWriter
import yaml

from ddz import _ddz_cpp
from ddz.nn.export import SPECIALIST_SCHEMAS
from ddz.bots import HeuristicBot
from ddz.env.rules import load_rule_spec
from ddz.nn.model import Model, load_arch_config
from ddz.nn.joint import JointModel, decision_counts
from ddz.obs.schema import encoder_hash
from ddz.train.checkpoint import load_checkpoint, save_checkpoint, save_policy_only
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan
from ddz.train.eval_fast import evaluate_paired_vs_bot
from ddz.train.faults import LivenessFault
from ddz.train.league import DEAL_SCHEME, LeaguePool
from ddz.train.learner import Learner, LearnerConfig
from ddz.train.landlord_focus import select_landlord, situations


def configure_training(args, learner, generation):
    """Resume the original schedule unless its parameters explicitly change."""
    keys = ("kl_stop", "mask_value", "high_value_weight", "teacher_coef",
            "teacher_rows", "opening_weight", "partner_weight")
    old = learner.plan
    if not old and all(getattr(args, key) is None for key in (*keys, "lr_final", "lr_decay_gens")):
        return None
    cfg = learner.cfg
    plan = old or TrainingPlan(generation, cfg.lr, cfg.lr, 0, cfg.kl_stop,
                               cfg.adv_clip, teacher_seed=args.seed)
    overrides = {k: getattr(args, k) for k in (*keys, "adv_clip") if getattr(args, k) is not None}
    if args.teacher_coef == 0:
        overrides.setdefault("opening_weight", 1.)
        overrides.setdefault("partner_weight", 1.)
    lr = args.lr if args.lr is not None else plan.lr
    decay = args.lr_decay_gens if args.lr_decay_gens is not None else plan.decay_gens
    final = args.lr_final if args.lr_final is not None else (plan.lr_final if decay else lr)
    if (lr, final, decay) != (plan.lr, plan.lr_final, plan.decay_gens):
        overrides.update(start=generation, lr=lr, lr_final=final, decay_gens=decay)
    if decay and final == lr:
        raise ValueError("For decay specify --lr-final below the initial learning rate")
    plan = replace(plan, **overrides)
    learner.configure_plan(plan)
    if not plan.teacher_coef:
        return None
    if generation < args.freeze_backbone_gens:
        raise ValueError("Cannot distill with a frozen play policy")
    from ddz.eval.douzero import DouZero
    # Upstream module initialization consumes CPU randomness before loading its weights.
    with torch.random.fork_rng(devices=[]):
        return DouZero("douzero-adp", learner.device)


def train_main(args: argparse.Namespace) -> None:
    if args.deterministic:
        # Must precede the first CUDA context/handle creation.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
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
    latest = run_dir / "ckpt_latest.pt"
    if latest.exists() and (not args.resume or Path(args.resume).resolve() != latest.resolve()):
        raise ValueError(f"Refusing to replace {latest}. Resume it or select a new --run-dir.")
    if args.resume and args.init:
        raise ValueError("--resume and --init are mutually exclusive")
    if args.save_interval <= 0 or args.snapshot_interval <= 0:
        raise ValueError("Save and snapshot intervals must be positive")

    # Save run manifest for reproducibility (SPEC Section 7.1)
    manifest = {
        "rule_id": rule.rule_id,
        "client_match_status": rule.client_match_status,
        "arch_profile": arch_cfg.arch_profile,
        "play_head": arch_cfg.play_head,
        "history_id": arch_cfg.history_id,
        "encoder_hash": encoder_hash(),
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "engine_sha256": sha256(Path(_ddz_cpp.__file__).read_bytes()).hexdigest(),
        "hw_config": hw,
        "seed": args.seed,
    }

    torch.manual_seed(args.seed)
    if args.joint and (not args.resume or rule.rule_id != "classic_rob_v1"
                       or args.freeze_backbone_gens or args.zero_init_bid):
        raise ValueError("Joint training requires a prepared classic_rob_v1 checkpoint and fixed backbone")
    if args.landlord_only and not args.joint:
        raise ValueError("--landlord-only requires --joint")
    model = JointModel(arch_cfg, landlord_only=args.landlord_only) if args.joint else Model(arch_cfg)
    manifest["parameters"] = model.count_parameters()
    pcounts = manifest["parameters"]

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
        seed=args.seed,
    )

    generation = 0
    next_episode_id = 1
    total_rows = 0
    total_episodes = 0
    episodes_per_gen = int(args.episodes_per_gen or hw["episodes_per_gen_init"])
    target_rows_min = int(hw["target_rows_min"])
    target_rows_max = int(hw["target_rows_max"])
    if args.landlord_only:
        target_rows_min //= 4
        target_rows_max //= 4
    best_eval_score = float("-inf")

    if args.resume:
        # Hash and load from the same open file even if another process
        # publishes a newer checkpoint by atomic rename.
        with Path(args.resume).open("rb") as source:
            manifest["resume_sha256"] = file_digest(source, "sha256").hexdigest()
            source.seek(0)
            ckpt = load_checkpoint(source, learner, rule_id=rule.rule_id,
                                   collector=collector, league=league)
        manifest["resume_schema"] = ckpt["schema"]
        if ckpt["schema"] == "ddz_ckpt_v1.2":
            print("[Migration] Legacy checkpoint lacks sampling, shuffle and league state. "
                  "Starting new streams and one anchor at the saved episode boundary.", flush=True)
        generation = int(ckpt["generation"])
        next_episode_id = int(ckpt["next_episode_id"])
        total_rows = int(ckpt["total_rows"])
        total_episodes = int(ckpt["total_episodes"])
        episodes_per_gen = int(args.episodes_per_gen or ckpt["episodes_per_gen"])
        if (run_dir / "heuristic_best.pt").exists():
            best_eval_score = float(ckpt.get("extra", {}).get("best_eval_score", best_eval_score))
        print(f"[Resume] Loaded {args.resume} at gen={generation}, total_rows={total_rows:,}")
    elif args.init:
        # Stage 1 -> Stage 2 transfer: load weights, zero-init bid head output (SPEC Section 7)
        with Path(args.init).open("rb") as source:
            manifest["init_sha256"] = file_digest(source, "sha256").hexdigest()
            source.seek(0)
            ckpt = torch.load(source, map_location=device, weights_only=False)
        if ckpt.get("schema") in SPECIALIST_SCHEMAS:
            raise ValueError("Specialist weights require joint preparation or --joint --resume")
        learner.model.load_state_dict(ckpt.get("model", ckpt), strict=False)
        if args.zero_init_bid:
            learner.model.bid_head.zero_init_output()
        print(f"[Init] Warm-started from {args.init} (zero_init_bid={args.zero_init_bid})")

    if args.resume or args.init:
        del ckpt
    if not args.resume:
        league.add_anchor(learner.publish(), generation=generation)
    if args.max_gens > 0 and generation >= args.max_gens:
        print(f"[Done] Already at gen={generation}. No files written.")
        return
    if args.landlord_anchor:
        if not args.landlord_only or not league.initial_anchor:
            raise ValueError("Landlord anchoring requires the P4-2 starting policy")
        learner.landlord_reference = league.initial_anchor.policy
    teacher = configure_training(args, learner, generation)
    if learner.plan:
        manifest["training_plan"] = asdict(learner.plan)
        manifest["teacher"] = teacher.meta if teacher else None
    for pg in learner.optimizer.param_groups:
        pg["lr"] = learner.plan.rate(generation + 1) if learner.plan else learner_cfg.lr
    # A v1.4+ resume inherits sampler and league settings. Command-line overrides
    # are applied after restoration, before any file in the run is changed.
    sampler = collector.sampling_options()
    for key in sampler:
        if getattr(args, key) is not None:
            sampler[key] = getattr(args, key)
    if args.cuda_graphs and args.incremental_gru is None:
        sampler["incremental_gru"] = True
    collector.configure_sampling(sampler, arch_cfg.uses_gru)
    if (args.long_league or args.milestone or args.challenger
            or args.milestone_interval is not None or args.milestone_capacity is not None):
        league.enable_long(args.milestone_interval if args.milestone_interval is not None
                           else league.milestone_interval or 2000,
                           args.milestone_capacity if args.milestone_capacity is not None
                           else league.milestone_capacity or 8)
        if args.milestone or args.challenger:
            template = learner.publish()
            for path in args.milestone:
                league.import_opponent(path, template, rule.rule_id, generation)
            if args.challenger:
                league.import_opponent(args.challenger, template, rule.rule_id, generation, challenger=True)
            del template
    if args.p5:
        from ddz.train import selfplay
        p5 = json.loads(Path(args.p5).read_text())
        if (not args.joint or args.landlord_only or teacher or not 1 <= p5['per_role'] <= 64
                or p5['interval'] < 1 or selfplay.teacher_info() != p5['teacher']):
            raise ValueError('Invalid P5 teacher or joint configuration')
        league.set_champions(p5['files'], learner.publish(), rule.rule_id, generation)
        manifest['p5'] = p5
    elif league.champions:
        raise ValueError('Resume a P5 checkpoint through the P5 registry')
    manifest.update(rule_spec=asdict(rule), learner_config=asdict(learner_cfg),
                    start_generation=generation, start_episode_id=next_episode_id,
                    deal_scheme=DEAL_SCHEME, args=vars(args), sampler=sampler, league=league.describe())
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(manifest, indent=2)
    (run_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
    with (run_dir / "sessions.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(manifest) + "\n")

    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    metrics_path = run_dir / "metrics.jsonl"
    heuristic_eval_bot = HeuristicBot(seed=99999)

    def checked_call(stage, fn, *pos, **kwargs):
        try:
            return fn(*pos, **kwargs)
        except LivenessFault as fault:
            path = fault.save(run_dir / "faults", generation=generation, stage=stage,
                              anchors={pid: v["generation"] for pid, v in league.describe()["versions"].items()})
            writer.close()
            raise RuntimeError(f"Invalid {stage} at gen={generation}. See {path}") from fault

    def save_latest():
        save_checkpoint(
            latest, learner, rule.rule_id, generation, next_episode_id,
            total_rows, total_episodes, episodes_per_gen,
            extra={"best_eval_score": best_eval_score}, collector=collector, league=league,
        )
        save_policy_only(run_dir / "policy_latest.pt", learner.publish(), rule.rule_id, generation, total_rows)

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
    print(f"Sampler={sampler} | milestone_interval={league.milestone_interval} | "
          f"milestones={[a.generation for a in league.milestones]} | "
          f"challenger={league.challenger.generation if league.challenger else None}", flush=True)
    if learner.plan:
        print(f"Training plan={learner.plan}", flush=True)

    t_run_start = time.perf_counter()
    last_ckpt_time = t_run_start
    last_saved_gen = generation
    redeal_zero_bootstrap = rule.redeal_target == "zero_bootstrap"

    # Initial gen-0 baseline evaluation vs HeuristicBot
    if args.eval_interval > 0 and generation == 0:
        ev0 = checked_call(
            "evaluation", evaluate_paired_vs_bot,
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

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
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
        batch, cstats = checked_call(
            "collection", collector.collect,
            plan=plan,
            policies=policy_map,
            full_history=arch_cfg.uses_gru,
            hist_cap=16,
            redeal_zero_bootstrap=redeal_zero_bootstrap,
        )
        search_due = bool(args.p5 and (generation - manifest['start_generation'] - 1) % p5['interval'] == 0)
        episodes = collector.pool.episode_results(include_actions=search_due)
        league_stats = league.outcomes(episodes, generation - 1)

        # 2. MC-PPO update
        if args.landlord_only:
            batch = select_landlord(batch)
            cstats = replace(cstats, num_rows=batch.num_rows, total_actions=batch.total_actions,
                             forced_train_rows=0)
        tstats = learner.update(batch, generation=generation, teacher=teacher)
        if search_due:
            search = selfplay.distill(learner, current_policy, episodes, generation, p5['per_role'], run_dir)
            print(f"  [P5] gen={generation} {search}", flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gen_wall = time.perf_counter() - gen_t0

        total_rows += cstats.num_rows
        total_episodes += cstats.num_episodes
        rows_per_s = cstats.num_rows / max(1e-6, gen_wall)
        dec_per_s = cstats.total_decisions_all_seats / max(1e-6, gen_wall)

        # Adapt the next generation to the configured range of valid rows.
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
            f"ent={tstats.entropy:.3f} kl={tstats.approx_kl:.4f}{kl_tag} lr={learner.optimizer.param_groups[0]['lr']:.3g} | "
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
            "gather_s": cstats.gather_s,
            "infer_s": cstats.infer_s,
            "step_s": cstats.step_s,
            "replay_s": cstats.replay_s,
            "infer_batches": cstats.infer_batches,
            "graph_batches": cstats.graph_batches,
            "decisions": cstats.total_decisions_all_seats,
            "forced_decisions": cstats.forced_decisions,
            "forced_train_rows": cstats.forced_train_rows,
            "network_decisions": cstats.network_decisions,
            "history_positions": cstats.history_positions,
            "league": league_stats,
            "old_v_s": tstats.old_v_s,
            "update_s": tstats.update_s,
            "loss_pi": tstats.loss_pi,
            "loss_v": tstats.loss_v,
            "loss_b": tstats.loss_b,
            "lr": learner.optimizer.param_groups[0]["lr"],
            "teacher_s": tstats.teacher_s,
            "teacher_counts": tstats.teacher_counts,
            "loss_teacher": tstats.loss_teacher,
            "high_rows": tstats.high_rows,
            "high_value_rmse": tstats.high_value_rmse,
            "high_adv_clip_frac": tstats.high_adv_clip_frac,
            "raw_adv_std": tstats.raw_adv_std,
            "grad_clip_rate": tstats.grad_clip_rate,
            "entropy": tstats.entropy,
            "approx_kl": tstats.approx_kl,
            "ppo_clip_frac": tstats.ppo_clip_frac,
            "adv_clip_frac": tstats.adv_clip_frac,
            "adv_rms": tstats.adv_rms,
            "grad_norm_pre": tstats.grad_norm_pre,
            "opt_steps": tstats.opt_steps,
            "kl_early_stopped": tstats.kl_early_stopped,
            "stop_kl": tstats.minibatch_kl[-1] if tstats.kl_early_stopped else None,
            "minibatch_sizes": tstats.minibatch_sizes,
            "minibatch_kl": tstats.minibatch_kl,
            "minibatch_grad_norm": tstats.minibatch_grad_norm,
            "updated_rows": tstats.updated_rows,
            "completed_epochs": tstats.completed_epochs,
            "effective_epochs": tstats.updated_rows / cstats.num_rows,
            "plan_sha256": sha256(b"".join(
                struct.pack("<QQiii", ep.episode_id, ep.seed, *ep.seat_policy) for ep in plan
            )).hexdigest(),
            "first_episode_id": plan[0].episode_id,
            "next_episode_id": next_episode_id,
            "liveness_faults": cstats.num_liveness_faults,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0,
            "redeals": cstats.total_redeals,
            "springs": cstats.total_springs,
            "bombs": cstats.total_bombs,
            "rockets": cstats.total_rockets,
            "vram_gib": vram_gib,
            "rss_gib": rss_gib,
        }
        if search_due:
            rec["search"] = search
        if args.joint:
            rec["joint_decisions"] = decision_counts(batch)
            if args.landlord_only:
                rec["loss_anchor"] = tstats.loss_anchor
                rec["landlord_focus"] = {k: int(v.sum()) for k, v in situations(batch.public).items()}
            for key, count in rec["joint_decisions"].items():
                writer.add_scalar(f"decisions/{key}", count, generation)
        for k in (
            "rows_per_s", "dec_per_s", "loss_pi", "loss_v", "loss_b",
            "lr", "loss_teacher", "teacher_s", "entropy", "approx_kl", "adv_rms", "adv_clip_frac",
            "grad_norm_pre", "effective_epochs", "peak_reserved_gib",
        ):
            writer.add_scalar(f"train/{k}", rec[k], generation)
        for key in ("high_value_rmse", "high_adv_clip_frac"):
            if rec[key] is not None:
                writer.add_scalar(f"train/{key}", rec[key], generation)

        # Periodic paired evaluation vs HeuristicBot
        if args.eval_interval > 0 and (generation % args.eval_interval == 0):
            ev = checked_call(
                "evaluation", evaluate_paired_vs_bot,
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
                save_policy_only(run_dir / "heuristic_best.pt", learner.publish(), rule.rule_id, generation, total_rows)
                star = " ★ HEURISTIC BEST"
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
            save_latest()
            last_saved_gen = generation
            last_ckpt_time = now

        # Permanent milestone policy archive (independent of frequent overwrite saves)
        if args.archive_interval > 0 and (generation % args.archive_interval == 0):
            save_policy_only(
                run_dir / f"policy_gen{generation:06d}.pt",
                learner.publish(), rule.rule_id, generation, total_rows,
            )

    if generation != last_saved_gen:
        save_latest()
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
    parser.add_argument("--lr-final", type=float, help="Cosine schedule floor")
    parser.add_argument("--lr-decay-gens", type=int, help="Updates from initial lr to floor (0 disables decay)")
    parser.add_argument("--kl-stop", type=float, help="Reject PPO minibatches exceeding this KL")
    parser.add_argument("--mask-value", action=argparse.BooleanOptionalAction,
                        help="Constrain PLAY value bins to current seat payout times powers of two")
    parser.add_argument("--high-value-weight", type=float, help="Critic weight for PLAY at public multiplier >=4")
    parser.add_argument("--teacher-coef", type=float, help="Auxiliary DouZero-ADP play cross-entropy coefficient")
    parser.add_argument("--teacher-rows", type=int, help="Maximum teacher labels per generation (default 4096)")
    parser.add_argument("--opening-weight", type=float, help="Teacher weight for landlord opening leads")
    parser.add_argument("--partner-weight", type=float, help="Teacher weight when responding to partner")
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--adv-clip", type=float, default=None)
    parser.add_argument("--snapshot-interval", type=int, default=50)
    parser.add_argument("--long-league", action="store_true", help="Mix older opponents with recent snapshots")
    parser.add_argument("--milestone", action="append", default=[], metavar="POLICY",
                        help="Add a frozen historical policy to the long league (repeatable)")
    parser.add_argument("--challenger", metavar="POLICY",
                        help="Designate a frozen opponent for 25%% of long slots when alternatives exist")
    parser.add_argument("--milestone-interval", type=int, help="Multiple of snapshot interval (default 2000)")
    parser.add_argument("--milestone-capacity", type=int, help="Archived models retained in memory (default 8)")
    parser.add_argument("--incremental-gru", action=argparse.BooleanOptionalAction,
                        help="Cache each observer's GRU state during frozen sampling")
    parser.add_argument("--skip-forced", action=argparse.BooleanOptionalAction,
                        help="Skip sole legal decisions in inference, keep their training rows")
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction,
                        help="Replay bucketed sampling graphs on CUDA (implies incremental GRU)")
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
    parser.add_argument("--landlord-anchor", action="store_true",
                        help="Regularize against the original P4-2 league anchor")
    parser.add_argument("--landlord-only", action="store_true", help="Resume P4-2 landlord training")
    parser.add_argument("--joint", action="store_true", help="Resume joint landlord and farmer play PPO")
    parser.add_argument("--p5", help="Verified champion list and search schedule for a P5 stage")
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max-gens", type=int, default=0, help="Absolute generation limit, including generations before resume (0 = unlimited)")
    parser.add_argument("--max-hours", type=float, default=0.0, help="0 = no time limit")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile fusion")
    parser.add_argument("--deterministic", action="store_true",
                        help="Require deterministic PyTorch kernels for same-machine replay checks")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    train_main(args)


if __name__ == "__main__":
    main()
