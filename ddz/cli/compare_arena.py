"""Compare candidates against the same opponent using paired differences by seed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ddz.cli.arena import read_scores
from ddz.train.arena import statistics


def _protocol(meta):
    # Old reports without an explicit controller or adapter identity cannot
    # establish that the two arms varied only the candidate.
    keys = ("arena_version", "mode", "rule", "search", "seed_source", "seed_file_sha256",
            "engine_sha256", "arena_sha256", "public_sha256", "cli_sha256",
            "encoder_hash", "seat_policy_ids", "play_controller", "bid_controller",
            "device", "hardware", "precision", "matmul_precision", "torch_version",
            "python_version", "cuda_version", "batch_seeds")
    if not all(k in meta for k in keys):
        raise ValueError("Incomplete evaluation protocol")
    # A new filesystem path does not change the identity of a frozen checkpoint.
    opponent = {k: v for k, v in meta["B"].items() if k != "path"}
    return {**{k: meta[k] for k in keys}, "B": opponent}


def compare(reference, candidates, resamples=10000, replay=False):
    base, initial, seeds = read_scores(reference, replay=replay)
    protocol = _protocol(base)
    if resamples < 1 or (base["seed_source"] == "holdout_file" and resamples < 10000):
        raise ValueError("Insufficient resamples")
    result = dict(protocol=protocol, reference=str(reference), A=base["A"],
                  reference_mean=base["scores"]["mean_diff"], num_seeds=len(initial),
                  seed_list_sha256=seeds, matches_sha256=base["matches_sha256"],
                  replayed=replay, comparisons=[])
    for folder in candidates:
        meta, scores, digest = read_scores(folder, replay=replay)
        if digest != seeds:
            raise ValueError(f"Different seeds or seed order in {folder}")
        for key, value in _protocol(meta).items():
            if protocol[key] != value:
                raise ValueError(f"Different {key} in {folder}")
        # Six (or two) primary games form one observation. Matched decks
        # usually reduce variance vs subtracting means of independent draws.
        delta = np.subtract(scores, initial)
        result["comparisons"].append(dict(candidate=str(folder), A=meta["A"],
            matches_sha256=meta["matches_sha256"], mean=meta["scores"]["mean_diff"],
            paired_change=statistics(delta, resamples)))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Original A vs frozen B")
    parser.add_argument("--candidate", type=Path, required=True, nargs="+", help="New A vs the same B")
    parser.add_argument("--replay", action="store_true", help="Also validate every action and outcome")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    data = compare(args.reference, args.candidate, args.resamples, args.replay)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
    for row in data["comparisons"]:
        d = row["paired_change"]
        print(f"{row['candidate']} change={d['mean_diff']:+.5f}, 95% CI={d['ci95']}")


if __name__ == "__main__":
    main()
