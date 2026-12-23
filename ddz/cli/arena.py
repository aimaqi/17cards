"""Frozen-policy arena. Uses development seeds unless an independent seed file is supplied."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import time

import torch

from ddz import _ddz_cpp
from ddz.env import finish
from ddz.env.rules import load_rule_spec
from ddz.eval import assets, public
from ddz.eval.assets import digest
from ddz.obs.schema import encoder_hash
from ddz.train import arena
from ddz.train.faults import LivenessFault


def read_seed_file(path: Path, expected_sha256: str) -> list[int]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256.lower():
        raise ValueError("Seed file SHA-256 mismatch")
    seeds = [int(line) for line in raw.decode("ascii").splitlines()]
    if len(set(seeds)) != len(seeds) or any(not 3 * 2**62 <= s < 2**64 for s in seeds):
        raise ValueError("Require distinct holdout seeds in [3*2**62, 2**64)")
    return seeds


def _seed_hash(seeds):
    digest = sha256()
    for seed in seeds:
        digest.update(seed.to_bytes(8, "big"))
    return digest.hexdigest()


def _result(scores):
    low, high = scores["ci95"]
    return "A" if low > 0 else ("B" if high < 0 else "inconclusive")


def _control_stats(report, resamples):
    # Each controlled role occurs exactly once per seed. Other roles are
    # endogenous to the bidding decisions and only get descriptive statistics.
    output = {}
    for role, scores in report.controls.items():
        if len(scores) != len(report.diffs):
            raise ValueError(f"Unpaired control for {role}")
        output[role] = arena.statistics(scores, resamples)
    return output


def read_scores(folder: Path, *, replay=False, official=False):
    """Validate seed groups and recompute scores, optionally replaying every action."""
    meta = json.loads((folder / "summary.json").read_text())
    path = folder / "matches.jsonl"
    if not meta["valid"] or digest(path) != meta["matches_sha256"]:
        raise ValueError("Invalid report or match file digest")
    report = arena.Report(meta["mode"])
    holdout = meta["first_seed"] is None
    source = "holdout_file" if holdout else "development"
    if meta.get("seed_source", source) != source:
        raise ValueError("Seed source mismatch")
    if holdout and (meta["num_seeds"] < 10000 or meta["resamples"] < 10000
                    or not meta.get("seed_file_sha256")):
        raise ValueError("Missing holdout commitment or insufficient sample size")
    if meta["tables"] != meta["num_seeds"] * arena.TABLES[meta["mode"]]:
        raise ValueError("Table count mismatch")
    if meta["rule"]["rule_id"] != arena.RULES[meta["mode"]]:
        raise ValueError("Rule mismatch")
    fixed_pids = ({0, 1} if meta["mode"] == "shared" else
                  {1} if meta["B"].get("name") in assets.WEIGHTS else set())
    if official:
        if meta["mode"] != "fixed":
            raise ValueError("Official referee requires fixed landlord mode")
        from ddz.cli.check_opponents import verify_table
        assets.use_douzero()
    seed_digest = sha256()
    seeds = set()
    with path.open() as f:
        for i, line in enumerate(f):
            data = json.loads(line)
            rows = data["tables"]
            seed = rows[0]["seed"]
            if type(seed) is not int or not arena.DEV_BASE <= seed < 2**64:
                raise ValueError("Invalid evaluation seed")
            if seed in seeds or (seed >= 3 * 2**62) != holdout:
                raise ValueError("Duplicate or out-of-range evaluation seed")
            seeds.add(seed)
            seed_digest.update(seed.to_bytes(8, "big"))
            if not holdout and seed != meta["first_seed"] + i:
                raise ValueError("Development seed order mismatch")
            if report.add(rows) != data["diff"]:
                raise ValueError("Seed order or score mismatch")
            for row in rows:
                if official:
                    verify_table(row)
                elif replay:
                    seats = tuple(i for i, pid in enumerate(row["seat_policy"]) if pid in fixed_pids)
                    arena.replay(row, fixed_bidders=seats)
    if "seed_list_sha256" in meta and meta["seed_list_sha256"] != seed_digest.hexdigest():
        raise ValueError("Seed list digest mismatch")
    if len(report.diffs) != meta["num_seeds"] or report.summary(meta["resamples"]) != meta["scores"]:
        raise ValueError("Summary mismatch")
    if "paired_result" in meta and meta["paired_result"] != _result(meta["scores"]):
        raise ValueError("Paired result mismatch")
    if "seat_changes" in meta and meta["seat_changes"] != _control_stats(report, meta["resamples"]):
        raise ValueError("Seat control summary mismatch")
    return meta, report.diffs, seed_digest.hexdigest()


def verify(folder: Path, official=False, seed_file=None, expected_sha256=None):
    if bool(seed_file) != bool(expected_sha256):
        raise ValueError("Supply --seed-file and --seed-sha256 together")
    expected = _seed_hash(read_seed_file(seed_file, expected_sha256)) if seed_file else None
    meta, _, actual = read_scores(folder, replay=True, official=official)
    if expected and (expected != actual or
                     (meta.get("seed_file_sha256") or "").lower() != expected_sha256.lower()):
        raise ValueError("Replayed seeds differ from the committed holdout file")
    print(f"Verified {meta['num_seeds']} seed clusters and all table replays.")


def run(args):
    with ExitStack() as stack:
        return _run(args, stack)


def _run(args, stack):
    if bool(args.seed_file) != bool(args.seed_sha256):
        raise ValueError("Supply --seed-file and --seed-sha256 together")
    if args.seed_file:
        if args.offset or args.num_seeds is not None:
            raise ValueError("Seed file replaces --offset and --num-seeds")
        seed_list = read_seed_file(args.seed_file, args.seed_sha256)
        args.num_seeds = len(seed_list)
        if args.num_seeds < 10000 or args.resamples < 10000:
            raise ValueError("Holdout requires >=10000 independent seeds and resamples")
    else:
        if args.num_seeds is None:
            args.num_seeds = 128
        seed_list = range(arena.DEV_BASE + args.offset, arena.DEV_BASE + args.offset + args.num_seeds)
    if args.num_seeds < 2 or min(args.resamples, args.batch_seeds, args.threads) < 1:
        raise ValueError("Need >=2 seeds and positive resamples/batch-seeds/threads")
    if args.offset < 0 or args.offset + args.num_seeds > 1 << 62:
        raise ValueError("Invalid development seed range")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32
    a, meta_a = arena.load_policy(args.a, device)
    if args.finish_guard:
        meta_a["finish_guard_sha256"] = digest(Path(finish.__file__))
    if args.opponent:
        if args.opponent == "perfectdou":
            from ddz.eval.perfect import PerfectDou
            b = PerfectDou(args.perfect_workers)
            stack.callback(b.close)
        else:
            from ddz.eval.douzero import DouZero
            b = DouZero(args.opponent, device)
        meta_b = b.meta
        meta_b.update(adapter_sha256=digest(Path(assets.__file__).with_name(
            "perfect.py" if args.opponent == "perfectdou" else "douzero.py")))
    else:
        b, meta_b = arena.load_policy(args.b, device)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(valid=False, arena_version=2, mode=args.mode, A=meta_a, B=meta_b, num_seeds=args.num_seeds,
                first_seed=None if args.seed_file else seed_list[0],
                seed_source="holdout_file" if args.seed_file else "development",
                seed_file_sha256=args.seed_sha256, seed_list_sha256=_seed_hash(seed_list),
                resamples=args.resamples, batch_seeds=args.batch_seeds,
                threads=args.threads, device=str(device), precision="bf16" if bf16 else "fp32",
                torch_version=str(torch.__version__), python_version=platform.python_version(),
                cuda_version=torch.version.cuda, matmul_precision=torch.get_float32_matmul_precision(),
                encoder_hash=encoder_hash(),
                engine_sha256=digest(Path(_ddz_cpp.__file__)), arena_sha256=digest(Path(arena.__file__)),
                rule=asdict(load_rule_spec(arena.RULES[args.mode])), search=False,
                hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                cli_sha256=digest(Path(__file__)), public_sha256=digest(Path(public.__file__)),
                seat_policy_ids={"0": "A", "1": "B"},
                play_controller="A" if args.mode == "bid" else "per-seat",
                bid_controller=("none" if args.mode == "fixed" else
                                "both fixed H>=4/6/7" if args.mode == "shared" else
                                "A native, B fixed H>=4/6/7" if args.opponent else "per-seat"))
    if getattr(a, "landlord_chain", 0) or getattr(b, "landlord_chain", 0):
        # Closing runs inside the policy even when the rollout search is off.
        from ddz import _ddz_search_cpp
        meta["closing_sha256"] = digest(Path(_ddz_search_cpp.__file__))
    rocket_mode = max(getattr(actor, "landlord_chain", 0) for actor in (a, b))
    if rocket_mode >= 3:
        from ddz.nn.closing import implementation_digest
        meta["rocket_sha256"] = implementation_digest(rocket_mode)
    summary = folder / "summary.json"
    summary.write_text(json.dumps(meta, indent=2))
    path = folder / "matches.jsonl"
    report = arena.Report(args.mode)
    per_seed = arena.TABLES[args.mode]
    slots = args.batch_seeds * per_seed
    pool = _ddz_cpp.EnvPool(args.threads, (slots + args.threads - 1) // args.threads, False)
    start = time.perf_counter()
    try:
        with path.open("x") as f:
            for i in range(0, args.num_seeds, args.batch_seeds):
                seeds = seed_list[i:i + args.batch_seeds]
                results = arena.play_batch(pool, (a, b), seeds, args.mode, device, bf16,
                                           finish_guard=args.finish_guard)
                for j, seed in enumerate(seeds):
                    rows = results[j * per_seed:(j+1) * per_seed]
                    diff = report.add(rows)
                    same_controller = not args.finish_guard or args.mode == "bid"
                    if same_controller and meta_a["sha256"] == meta_b["sha256"] and diff != 0:
                        raise RuntimeError(f"Identical policy control failed at seed {seed}")
                    f.write(json.dumps(dict(diff=diff, tables=rows), separators=(",", ":")) + "\n")
                if i % (args.batch_seeds * 10) == 0:
                    print(f"{len(report.diffs)}/{args.num_seeds} seeds, {time.perf_counter()-start:.1f}s", flush=True)
    except LivenessFault as error:
        error.save(folder, stage="arena", mode=args.mode)
        raise
    seconds = time.perf_counter() - start
    scores = report.summary(args.resamples)
    meta.update(valid=True, scores=scores, matches_sha256=digest(path),
                paired_result=_result(scores),
                seat_changes=_control_stats(report, args.resamples),
                tables=args.num_seeds * per_seed, match_seconds=seconds,
                tables_per_hour=args.num_seeds * per_seed * 3600. / seconds)
    tmp = summary.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False))
    tmp.replace(summary)
    print(f"{args.mode} {meta['tables']} tables, A-B={scores['mean_diff']:+.5f}, "
          f"95% CI={scores['ci95']} -> {summary}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, help="Candidate policy or training checkpoint")
    ref = parser.add_mutually_exclusive_group()
    ref.add_argument("--b", type=Path, help="Frozen reference")
    ref.add_argument("--opponent", choices=assets.WEIGHTS, help="Pinned external reference")
    parser.add_argument("--perfect-workers", type=int, default=4)
    parser.add_argument("--out", type=Path, help="New result directory")
    parser.add_argument("--mode", choices=arena.RULES, default="free")
    parser.add_argument("--num-seeds", type=int, help="Development sample count (default 128)")
    parser.add_argument("--seed-file", type=Path, help="Independent holdout, one decimal seed per line")
    parser.add_argument("--seed-sha256", help="Precommitted hash of the exact holdout file")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--batch-seeds", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--finish-guard", action="store_true",
                        help="Only for A's play policy: take provably maximal immediate wins")
    parser.add_argument("--verify", type=Path, help="Replay all matches and recompute a saved report")
    parser.add_argument("--official", action="store_true", help="Also replay fixed tables in DouZero")
    args = parser.parse_args(argv)
    if args.verify:
        verify(args.verify, args.official, args.seed_file, args.seed_sha256)
    elif args.official:
        parser.error("--official requires --verify")
    elif args.a and (args.b or args.opponent) and args.out:
        run(args)
    else:
        parser.error("provide --a, --b/--opponent and --out or --verify")


if __name__ == "__main__":
    main()
