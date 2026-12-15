"""Compare frozen sampling implementations. Timing and teacher-forced error checks are separate."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.eval.assets import digest
from ddz.train import collector, sampling
from ddz.train.arena import DEV_BASE, load_policy
from ddz.train.collector import Collector

MODES = {"full": (False, False), "gru": (True, False), "skip": (False, True), "both": (True, True)}


def plan_for(count, rule, npolicies, seed=2026):
    rng = np.random.default_rng(seed)
    plan = []
    for i in range(count):
        seats = [0, 0, 0]
        n = int(rng.choice(3, p=[.7, .2, .1])) if npolicies > 1 else 0
        for s in rng.choice(3, size=n, replace=False):
            seats[s] = int(rng.integers(1, npolicies))
        plan.append(_ddz_cpp.EpisodeSpec(i+1, DEV_BASE + 60_000_000 + i, rule, seats))
    return plan


def _log_probs(logits, starts, lengths):
    """Independent segmented FP64 reference, stable even for very unlikely moves."""
    x = logits.astype(np.float64) - np.repeat(np.maximum.reduceat(logits, starts), lengths)
    return x - np.repeat(np.log(np.add.reduceat(np.exp(x), starts)), lengths)


def _decision_sample(batch, logits):
    public = batch["public"]
    phase = public[:, :4].argmax(axis=1)
    play = phase == 3
    phase[play] += (-public[play, 15:18].argmax(axis=1)) % 3
    starts = batch["offsets"][:-1]
    lengths = np.diff(batch["offsets"])
    lp = _log_probs(logits, starts, lengths)
    entropy = -np.add.reduceat(np.exp(lp) * lp, starts)
    return np.column_stack((phase, lengths, entropy))


def _decision_summary(samples):
    """Current-policy rows only. Forced moves do not depress the reported entropy."""
    phases, lengths, entropy = np.concatenate(samples).T
    result = {}
    names = ("call", "rob", "double", "landlord", "farmer_down", "farmer_up", "all")
    for i, name in enumerate(names):
        rows = phases == i if name != "all" else np.ones(len(phases), dtype=bool)
        if not rows.any():
            continue
        legal = lengths[rows]
        active = entropy[rows & (lengths > 1)]
        result[name] = dict(rows=len(legal), forced=int((legal == 1).sum()),
                            forced_rate=float((legal == 1).mean()),
                            nonforced_entropy_nats=float(active.mean()) if len(active) else None,
                            legal_p50_p95_max=np.percentile(legal, [50, 95, 100]).tolist())
    return result


def _errors(scores, baseline, current, offsets, keep, picks, logp, ref_picks, ref_logp):
    if not np.isfinite(current).all() or not np.isfinite(logp).all():
        raise FloatingPointError("Nonfinite sampling outputs")
    forced = np.diff(offsets) == 1
    if picks[forced].any() or logp[forced].any():
        raise AssertionError("Nonzero forced pick or log probability")
    valid_actions = np.repeat(keep, np.diff(offsets))
    ref = baseline[valid_actions]
    scores["logit"].append(np.abs(ref - current))
    # Compare log p of the same reference action. A different sampled action
    # does not by itself imply a large change in the underlying distribution.
    scores["changed"].append(picks != ref_picks)
    if not keep.any():
        return
    lengths = np.diff(offsets)[keep]
    starts = np.cumsum(lengths) - lengths

    p = _log_probs(ref, starts, lengths)
    q = _log_probs(current, starts, lengths)
    same = starts + ref_picks[keep]
    measured = q[starts + picks[keep]]
    np.testing.assert_allclose(logp[keep], measured, rtol=1e-5, atol=2e-5)
    scores["logp"].append(np.abs(q[same] - ref_logp[keep]))
    tv = 0.5 * np.add.reduceat(np.abs(np.exp(p) - np.exp(q)), starts)
    scores["total_variation"].append(tv)


@torch.inference_mode()
def audit(plan, policies, make, modes=MODES):
    """Run all variants on exactly the reference trajectories, even when samples differ."""
    collectors = {name: make(name) for name in modes}
    for c in collectors.values():
        c.pool.reset_generation(plan, c.incremental_gru, c.incremental_gru and c.skip_forced)
    base = collectors["full"]
    stats = {name: defaultdict(list) for name in modes if name != "full"}

    def take(c):
        parts = c._trace_logits
        logits = torch.cat(parts).float().cpu().numpy() if parts else np.empty(0, np.float32)
        parts.clear()
        return logits

    for c in collectors.values():
        c._trace_logits = []
    decisions = forced = 0
    current = []
    while not base.pool.is_done():
        batches = {k: c.pool.gather_batches(True, 16) for k, c in collectors.items()}
        chosen = []
        for group in zip(*batches.values(), strict=True):
            b = group[0]
            pid = b["policy_id"]
            pol = policies[pid]
            ref, ref_logp = base._infer_policy_batch_gpu(pol, pid, b)
            ref, ref_logp = ref.cpu().numpy(), ref_logp.cpu().numpy()
            logits = take(base)
            if not np.isfinite(logits).all() or not np.isfinite(ref_logp).all():
                raise FloatingPointError("Nonfinite reference outputs")
            if pid == 0:
                current.append(_decision_sample(b, logits))
            chosen.append((b["slot_ids"], b["seats"], ref, ref_logp))
            decisions += len(ref)
            active = np.diff(b["offsets"]) > 1
            forced += int((~active).sum())
            for name, other in zip(stats, group[1:], strict=True):
                c = collectors[name]
                for key in ("policy_id", "slot_ids", "seats", "offsets", "legal_rec", "cards", "public"):
                    if not np.array_equal(b[key], other[key]):
                        raise AssertionError(f"{key} differs in {name}")
                keep = active if c.skip_forced else np.ones_like(active)
                if c.incremental_gru:
                    starts = other["hist_start"]
                    sizes = other["mask"].sum(1)
                    if not np.array_equal((starts + sizes)[keep], b["mask"].sum(1)[keep]):
                        raise AssertionError("Stale history cursor")
                    rows, cols = np.nonzero(other["mask"] & keep[:, None])
                    if not np.array_equal(other["hist"][rows, cols], b["hist"][rows, starts[rows]+cols]):
                        raise AssertionError("Misoriented incremental history")
                pick, lp = c._infer_policy_batch_gpu(pol, pid, other)
                _errors(stats[name], logits, take(c), b["offsets"], keep,
                        pick.cpu().numpy(), lp.cpu().numpy(), ref, ref_logp)
                if not torch.equal(c.sample_gen.get_state(), base.sample_gen.get_state()):
                    raise AssertionError("Sampling streams diverged on the same trajectory")
        actions = [np.concatenate(x) for x in zip(*chosen, strict=True)]
        for c in collectors.values():
            c.pool.step_batches(*actions)
    expected = base.pool.build_train_batch(True, 16, True)
    if expected["num_liveness_faults"]:
        raise RuntimeError("Fault in sampler audit")
    for name in stats:
        actual = collectors[name].pool.build_train_batch(True, 16, True)
        for k in expected:
            if not np.array_equal(expected[k], actual[k]):
                raise AssertionError(f"Replay differs in {name}/{k}")
    result = dict(decisions=decisions, forced=forced, rows=len(expected["picks"]),
                  redeals=expected["total_redeals"], same_replay=True, same_rng=True,
                  current=_decision_summary(current))
    if result["current"]["all"]["rows"] != result["rows"]:
        raise AssertionError("Lost training rows in the sampler")
    for name, arrays in stats.items():
        result[name] = {}
        for k, values in arrays.items():
            a = np.concatenate(values)
            result[name][k] = dict(mean=float(a.mean()), max=float(a.max()),
                                   p99=float(np.quantile(a.astype(np.float64), .99)), n=len(a))
    return result


def timing(plan, policies, make, trials, device, modes=MODES):
    """Interleave modes, resetting the sampling RNG each time. One full warm-up per mode."""
    runners = {name: make(name) for name in modes}
    initial = runners["full"].sample_gen.get_state()
    samples = defaultdict(list)
    for t in range(trials + 1):
        names = list(modes)
        for name in names[t % len(names):] + names[:t % len(names)]:
            c = runners[name]
            c.sample_gen.set_state(initial)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            batch, stats = c.collect(plan, dict(enumerate(policies)))
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not torch.isfinite(batch.old_logp).all():
                raise FloatingPointError("Nonfinite old log probability")
            if t:
                row = dict(**asdict(stats), elapsed=elapsed, rows_per_s=stats.num_rows/elapsed,
                           decisions_per_s=stats.total_decisions_all_seats/elapsed)
                if device.type == "cuda":
                    row.update(peak_allocated=torch.cuda.max_memory_allocated(),
                               peak_reserved=torch.cuda.max_memory_reserved())
                samples[name].append(row)
                print(t, name, round(row["rows_per_s"]), "rows/s", flush=True)
            del batch
    return samples


class _ProfileCollector(Collector):
    """Record stream intervals in a dedicated pass, outside the throughput trials."""
    events = None

    def _infer_policy_batch_gpu(self, policy, pid, b):
        if self.events is None:
            return super()._infer_policy_batch_gpu(policy, pid, b)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = super()._infer_policy_batch_gpu(policy, pid, b)
        end.record()
        self.events.append((start, end))
        return result


def profile_stream(plan, policies, make, modes):
    """Intervals include transfers and stream idle gaps. They are not kernel-active time."""
    summary = {}
    policy_map = dict(enumerate(policies))
    for name in modes:
        c = make(name, _ProfileCollector)
        initial = c.sample_gen.get_state()
        c.collect(plan, policy_map)
        torch.cuda.synchronize()
        c.sample_gen.set_state(initial)
        c.events = []
        torch.cuda.reset_peak_memory_stats()
        batch, stats = c.collect(plan, policy_map)
        torch.cuda.synchronize()
        intervals = np.array([a.elapsed_time(b) for a, b in c.events])
        summary[name] = dict(**asdict(stats), stream_ms=float(intervals.sum()),
                             policy_batches=len(intervals),
                             batch_ms_p50_p95_max=np.percentile(intervals, [50, 95, 100]).tolist(),
                             peak_allocated=torch.cuda.max_memory_allocated(),
                             peak_reserved=torch.cuda.max_memory_reserved())
        del batch, c
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, required=True, nargs="+", help="Current followed by frozen anchors")
    p.add_argument("--rule", default="classic_rob_v1", choices=("classic_rob_v1", "dz_fixed_v1"))
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--graphs", action="store_true", help="Include CUDA graph comparisons")
    p.add_argument("--profile-stream", action="store_true",
                   help="Extra pass measuring CUDA stream intervals per policy batch")
    p.add_argument("--episodes", type=int, default=1051)
    p.add_argument("--audit-episodes", type=int, default=256)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--envs-per-thread", type=int, default=96)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if (min(args.episodes, args.threads, args.envs_per_thread) < 1 or
            min(args.audit_episodes, args.trials) < 0 or not (args.audit_episodes or args.trials or args.profile_stream)):
        p.error("Invalid sample counts")
    if args.profile_stream and args.device != "cuda":
        p.error("--profile-stream needs --device cuda")
    modes = MODES.copy()
    if args.graphs:
        if args.device != "cuda":
            p.error("--graphs needs --device cuda")
        modes.update(graph=(True, False), graph_skip=(True, True))
    torch.set_num_threads(1)
    device = torch.device(args.device)
    policies, meta = zip(*(load_policy(path, device) for path in args.policy), strict=True)
    if not all(pol.cfg.uses_gru for pol in policies):
        p.error("A full-history GRU is required")

    def make(name, cls=Collector):
        gru, skip = modes[name]
        c = cls(args.threads, args.envs_per_thread, device=device, use_bf16=not args.fp32,
                incremental_gru=gru, skip_forced=skip, seed=2028, cuda_graphs=name.startswith("graph"))
        if args.fp32:
            torch.set_float32_matmul_precision("highest")
        return c

    result = dict(policies=meta, options=vars(args), torch=str(torch.__version__),
                  engine_sha256=digest(Path(_ddz_cpp.__file__)),
                  collector_sha256=digest(Path(collector.__file__)),
                  sampling_sha256=digest(Path(sampling.__file__)),
                  precision=("bf16" if device.type == "cuda" and not args.fp32
                             and torch.cuda.is_bf16_supported() else "fp32"),
                  device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu")
    if args.audit_episodes:
        result["audit"] = audit(plan_for(args.audit_episodes, args.rule, len(policies)), policies, make, modes)
        print(json.dumps(result["audit"]), flush=True)
    if args.trials:
        result["timings"] = timing(plan_for(args.episodes, args.rule, len(policies)), policies,
                                   make, args.trials, device, modes)
    if args.profile_stream:
        result["profile"] = profile_stream(plan_for(args.episodes, args.rule, len(policies)),
                                           policies, make, modes)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(result, f, default=str, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
