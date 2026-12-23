"""Summarize isolated training runs without treating a skipped PPO step as extra throughput."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


def summarize(rows, epochs, warmup=0.0):
    """Use differences of the wall clock, including inter-generation overhead."""
    if warmup < 0 or epochs < 1:
        raise ValueError("Invalid warm-up or epoch count")
    totals, sources, versions, roles = Counter(), Counter(), Counter(), defaultdict(Counter)
    keys = ("rows", "episodes", "decisions", "updated_rows", "opt_steps", "kl_early_stopped",
            "redeals", "forced_decisions", "forced_train_rows", "network_decisions",
            "infer_batches", "graph_batches", "history_positions", "collect_s", "gather_s",
            "infer_s", "step_s", "replay_s", "old_v_s", "update_s")
    previous = None
    first_lr = None
    high_rows = 0
    high_sq = high_clipped = teacher_s = teacher_loss = 0.
    teacher_counts = Counter()
    joint_decisions = Counter()
    focus = Counter()
    anchor_loss = 0.
    peak = dict(peak_allocated_gib=0, peak_reserved_gib=0, rss_gib=0)
    seat_counts = [0, 0, 0]
    for r in rows:
        prior = previous["wall_total_s"] if previous else 0.0
        if previous and (r["gen"] != previous["gen"] + 1 or
                         r["first_episode_id"] != previous["next_episode_id"] or
                         r["total_rows"] != previous["total_rows"] + r["rows"]):
            raise ValueError("Non-contiguous trial")
        elapsed = r["wall_total_s"] - prior
        if elapsed <= 0 or r["next_episode_id"] - r["first_episode_id"] != r["episodes"]:
            raise ValueError("Expected one continuous run with valid episode counts")
        if (any(not math.isfinite(v) for v in r.values() if isinstance(v, float)) or
                any(not math.isfinite(v) for k in ("minibatch_kl", "minibatch_grad_norm") for v in r[k])):
            raise ValueError(f"Nonfinite metrics at generation {r['gen']}")
        # A KL stop is logged after computing the final gradient, before
        # applying it. Only the first opt_steps batches changed the model.
        if (r["liveness_faults"] or r["rows"] <= 0
                or sum(r["minibatch_sizes"][:r["opt_steps"]]) != r["updated_rows"]
                or len(r["minibatch_sizes"]) != r["opt_steps"] + int(r["kl_early_stopped"])
                or r["completed_epochs"] != r["updated_rows"] // r["rows"]
                or r["updated_rows"] > r["rows"] * epochs
                or (r["updated_rows"] < r["rows"] * epochs) != r["kl_early_stopped"]):
            raise ValueError(f"Invalid PPO accounting at generation {r['gen']}")
        previous = r
        if prior < warmup:
            continue
        if not totals:
            first = r["gen"]
            first_lr = r.get("lr")
        if "high_rows" in r:
            n = r["high_rows"]
            if n < 0 or n > r["rows"]:
                raise ValueError("Invalid high multiplier row count")
            if n:
                high_rows += n
                high_sq += n * r["high_value_rmse"]**2
                high_clipped += n * r["high_adv_clip_frac"]
            counts = r["teacher_counts"]
            if counts and not (0 <= counts["opening"] + counts["partner"] <= counts["labeled"]
                               <= counts["eligible"] <= r["rows"]):
                raise ValueError("Invalid teacher counts")
            teacher_counts.update(counts)
            teacher_s += r["teacher_s"]
            teacher_loss += r["loss_teacher"] * r["updated_rows"]
        focus.update(r.get("landlord_focus", {}))
        anchor_loss += r.get("loss_anchor", 0.) * r["updated_rows"]
        joint_decisions.update(r.get("joint_decisions", {}))
        totals.update({k: r[k] for k in keys})
        totals.update(generations=1, wall_s=elapsed)
        if r["completed_epochs"] == epochs:
            totals.update(full_generations=1, full_rows=r["rows"], full_wall_s=elapsed)
        for k in peak:
            peak[k] = max(peak[k], r[k])
        league = r["league"]
        if (sum(league["frozen_seat_counts"]) != r["episodes"]
                or sum(g["games"] for g in league["lineups"]) != r["episodes"]):
            raise ValueError("Incomplete league accounting")
        totals["mixed_farmers"] += league["mixed_farmers"]
        for j, count in enumerate(league["frozen_seat_counts"]):
            seat_counts[j] += count
        for group in league["lineups"]:
            for pid in group["pids"]:
                if pid:
                    entry = league["versions"][str(pid)]
                    sources[entry["source"]] += group["games"]
                    versions[entry["generation"]] += group["games"]
        for role, stat in league["current_vs_frozen"].items():
            roles[role].update(stat)
    if not totals:
        raise ValueError("No complete generations after warm-up")
    if sum(sources.values()) != seat_counts[1] + 2 * seat_counts[2]:
        raise ValueError("Inconsistent frozen seat counts")
    rates = {f"{k}_per_s": totals[k] / totals["wall_s"]
             for k in ("rows", "decisions", "updated_rows", "episodes")}
    rates.update(full_epoch_rows_per_s=(totals["full_rows"] / totals["full_wall_s"]
                                        if totals["full_wall_s"] else None),
                 kl_stop_rate=totals["kl_early_stopped"]/totals["generations"],
                 effective_epochs=totals["updated_rows"]/totals["rows"],
                 mixed_farmer_rate=totals["mixed_farmers"]/totals["episodes"])
    diagnostics = {}
    if first_lr is not None:
        diagnostics = dict(
            first_lr=first_lr, last_lr=previous["lr"], high_rows=high_rows,
            high_value_rmse=math.sqrt(high_sq / high_rows) if high_rows else None,
            high_adv_clip_frac=high_clipped / high_rows if high_rows else None,
            teacher_counts=dict(teacher_counts), teacher_s=teacher_s,
            loss_teacher=teacher_loss / totals["updated_rows"] if totals["updated_rows"] else None)
    if focus:
        diagnostics["landlord_focus"] = dict(focus)
        diagnostics["loss_anchor"] = anchor_loss / max(1, totals["updated_rows"])
    if joint_decisions:
        diagnostics["joint_decisions"] = dict(joint_decisions)
    return dict(first_generation=first, last_generation=previous["gen"], totals=totals, rates=rates,
                diagnostics=diagnostics,
                peaks=peak, frozen_seat_counts=seat_counts, frozen_seats_by_source=sources,
                frozen_seats_by_generation=versions, current_vs_frozen=roles)


def trial(path: Path, warmup):
    manifest = json.loads((path / "manifest.json").read_bytes())
    metrics = (path / "metrics.jsonl").read_bytes()
    data = summarize(map(json.loads, metrics.splitlines()), manifest["learner_config"]["ppo_epochs"], warmup)
    expected = data["totals"]["decisions"]
    if manifest["sampler"]["skip_forced"]:
        expected -= data["totals"]["forced_decisions"]
    if data["totals"]["network_decisions"] != expected:
        raise ValueError("Inconsistent forced-action accounting")
    data.update(metrics_sha256=sha256(metrics).hexdigest(), sampler=manifest["sampler"],
                training_plan=manifest.get("training_plan"), teacher=manifest.get("teacher"),
                start_generation=manifest["start_generation"], warmup=warmup,
                league=manifest["league"], resume=manifest["args"]["resume"],
                resume_sha256=manifest.get("resume_sha256"), engine_sha256=manifest.get("engine_sha256"))
    if (path / "policy_latest.pt").is_file():
        data["policy_sha256"] = sha256((path / "policy_latest.pt").read_bytes()).hexdigest()
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path, help="One uninterrupted training process per folder")
    p.add_argument("--warmup", type=float, default=0., help="Exclude generations starting before this many seconds")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    data = {str(path): trial(path, args.warmup) for path in args.runs}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
    for path, run in data.items():
        rates = run["rates"]
        print(f"{path} {rates['rows_per_s']:.0f} rows/s, {rates['updated_rows_per_s']:.0f} "
              f"updated rows/s, KL stops {rates['kl_stop_rate']:.2%}")


if __name__ == "__main__":
    main()
