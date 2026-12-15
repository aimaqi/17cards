"""Measure frozen pre-update PPO signals on fresh development deals without training."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ddz import _ddz_cpp
from ddz.env.rules import load_rule_spec
from ddz.env.types import ActorBatch, CSR
from ddz.eval.assets import digest
from ddz.nn.model import Model, load_arch_config
from ddz.obs.csr import segment_entropy, segment_log_softmax
from ddz.train.arena import DEV_BASE
from ddz.train.checkpoint import load_checkpoint
from ddz.train.collector import Collector
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner, LearnerConfig, _slice_csr_gpu, balanced_minibatches


@torch.inference_mode()
def replay_signals(learner, batch, rng):
    """Re-evaluate actions with shuffled, full-prefix learner batches at unchanged weights."""
    device, cfg = learner.device, learner.cfg
    values = learner.compute_old_v(batch).numpy()
    cards, pub, hist, mask, rec, off, picks = (
        x.to(device) for x in (batch.cards, batch.public, batch.hist, batch.mask,
                               batch.legal_rec, batch.offsets, batch.picks))
    if learner.model.cfg.uses_gru and device.type == "cuda":
        pad = -hist.shape[1] % 32
        hist = F.pad(hist, (0, 0, 0, pad))
        mask = F.pad(mask, (0, pad))
    batch_lp = batch.old_logp.to(device)
    rows = batch.num_rows
    result = torch.empty((rows, 2), dtype=torch.float32, device=device)
    perm = rng.permutation(rows)
    lens = np.diff(batch.offsets.numpy())
    lengths = batch.mask.numpy().sum(1)
    pos = 0
    for size in balanced_minibatches(rows, cfg.minibatch_states):
        end = pos + size
        while pos < end:
            group = perm[pos:min(end, pos + cfg.microbatch_max_states)]
            action_counts = np.cumsum(lens[group])
            take = max(1, action_counts.searchsorted(cfg.microbatch_max_actions, side="right"))
            group = group[:take]
            idx = torch.from_numpy(group).to(device)
            moves, offsets, owner = _slice_csr_gpu(rec, off, idx, int(action_counts[take-1]))
            width = hist.shape[1]
            if learner.model.cfg.uses_gru:
                width = 32 * ((max(1, int(lengths[group].max())) + 31) // 32)
            obs = ActorBatch(cards[idx], pub[idx], hist[idx, :width], mask[idx, :width])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=learner.use_bf16):
                h = learner.model.encode(obs)
                logits = learner.model.logits(h, obs, CSR(moves, offsets), owner)
            lp = segment_log_softmax(logits, offsets, owner)
            result[idx, 0] = lp[offsets[:-1].long() + picks[idx]] - batch_lp[idx]
            result[idx, 1] = segment_entropy(lp, offsets, owner)
            pos += take
    delta, entropy = result.cpu().numpy().T
    public = batch.public.numpy()
    stage = public[:, :4].argmax(1)
    play = stage == 3
    stage[play] += (-public[play, 15:18].argmax(1)) % 3
    # Public base multiplier at the time of the decision. Excludes end-of-game
    # events, seat-specific doubles and any future bids or plays.
    power = public[:, 35:38].sum(1)
    advantage = batch.targets.numpy() / cfg.score_scale - values
    return np.column_stack((stage, power, lens, advantage, delta, entropy))


def summarize(samples, score_scale, clip_eps):
    """One observation per trainable row. Forced decisions still train the critic."""
    data = np.concatenate(samples)
    if not np.isfinite(data).all():
        raise FloatingPointError("Nonfinite pre-update signal")
    stage, power, legal, advantage, delta, entropy = data.T
    if np.any(legal < 1) or np.any(delta[legal == 1]):
        raise ValueError("Invalid legal count or nonzero forced-action log ratio")
    log_ratio = np.clip(delta, -20., 20.)
    ratio_change = np.expm1(log_ratio)
    kl = ratio_change - log_ratio
    sq = advantage ** 2
    total_sq = sq.sum()

    def stats(rows):
        active = rows & (legal > 1)
        return dict(rows=int(rows.sum()), forced=int((rows & ~active).sum()),
                    nonforced_normalized_entropy=float(entropy[active].mean()) if active.any() else None,
                    raw_adv_mean=float(advantage[rows].mean()), raw_adv_var=float(advantage[rows].var()),
                    value_rmse_points=float(np.sqrt(sq[rows].mean()) * score_scale),
                    squared_error_share=float(sq[rows].sum()/total_sq) if total_sq else None,
                    pre_update_kl=float(kl[rows].mean()),
                    ppo_clip_fraction=float((np.abs(ratio_change[rows]) > clip_eps).mean()),
                    abs_log_ratio_p99_max=np.percentile(abs(delta[rows]), [99, 100]).tolist())

    names = ("call", "rob", "double", "landlord", "farmer_down", "farmer_up")
    return dict(all=stats(legal > 0),
                by_stage={name: stats(stage == i) for i, name in enumerate(names) if (stage == i).any()},
                by_public_multiplier={str(2**int(p)): stats(power == p) for p in np.unique(power)})


def run(args):
    if min(args.batches, args.episodes, args.threads, args.slots) < 1:
        raise ValueError("Positive batch and environment sizes required")
    if args.offset < 0 or args.offset + args.batches * args.episodes > 1 << 62:
        raise ValueError("Development seed range exceeded")
    rule = load_rule_spec(args.rule)
    cfg = LearnerConfig(score_scale=rule.score_scale, use_bf16=not args.fp32,
                        minibatch_states=2048, microbatch_max_states=2048, microbatch_max_actions=131072)
    learner = Learner(Model(load_arch_config(args.arch)), cfg, args.device)
    with args.ckpt.open("rb") as source:
        checkpoint_sha = file_digest(source, "sha256").hexdigest()
        source.seek(0)
        ckpt = load_checkpoint(source, learner, load_optimizer=False, rule_id=args.rule)
    if "league" not in ckpt:
        raise ValueError("Need a checkpoint with frozen league state")
    state = ckpt["league"]
    league = LeaguePool(args.device, **{k: v for k, v in state["config"].items() if k != "deal_scheme"})
    policy = learner.publish()
    league.load_state_dict(state, policy)
    policies = league.build_policy_map(policy)
    collector = Collector(args.threads, args.slots, False, args.device, seed=args.seed,
                          use_bf16=cfg.use_bf16, incremental_gru=args.cuda_graphs, cuda_graphs=args.cuda_graphs)
    if args.fp32:
        torch.set_float32_matmul_precision("highest")
    rng = np.random.default_rng(args.seed)
    samples, redeals = [], 0
    # Use a private copy of the checkpoint's seat scheduler. The cards and
    # action draws are on development-only streams, with no optimizer steps.
    for i in range(args.batches):
        first = i * args.episodes
        plan, _ = league.build_generation_plan(args.episodes, args.rule, first + 1)
        for j, spec in enumerate(plan):
            spec.seed = DEV_BASE + args.offset + first + j
        batch, stats = collector.collect(plan, policies, full_history=policy.cfg.uses_gru,
                                         redeal_zero_bootstrap=rule.redeal_target == "zero_bootstrap")
        redeals += stats.total_redeals
        samples.append(replay_signals(learner, batch, rng))
    return dict(checkpoint_sha256=checkpoint_sha, generation=ckpt["generation"],
                engine_sha256=digest(Path(_ddz_cpp.__file__)), diagnostic_sha256=digest(Path(__file__)),
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                precision="bf16" if learner.use_bf16 else "fp32", torch_version=str(torch.__version__),
                first_seed=DEV_BASE + args.offset, episodes=args.batches * args.episodes, redeals=redeals,
                score_scale=cfg.score_scale, clip_eps=cfg.clip_eps, minibatch_states=cfg.minibatch_states,
                **summarize(samples, cfg.score_scale, cfg.clip_eps))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rule", choices=("classic_rob_v1", "dz_fixed_v1"), default="classic_rob_v1")
    p.add_argument("--arch", default="large_v1")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--episodes", type=int, default=1051, help="Episodes per batch")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--slots", type=int, default=96, help="Environment slots per thread")
    p.add_argument("--offset", type=int, default=30_000_000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--cuda-graphs", action="store_true")
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["all"])


if __name__ == "__main__":
    main()
