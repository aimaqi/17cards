"""Compare candidates against the same opponent using paired differences by seed."""
from __future__ import annotations

import argparse
from hashlib import sha256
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


def shared_roles(folder):
    """Read verified shared clusters. One observation per deal for every role."""
    values = {key: [] for key in ('landlord', 'farmer_down', 'farmer_up',
                                   'per_farmer_pair', 'pair_win_pp', 'pair_raw')}
    controls = sha256()
    moves = []
    with (folder / 'matches.jsonl').open() as f:
        for line in f:
            rows = json.loads(line)['tables']
            control = rows[-1]
            # FP32 batch shapes can change a near-tied external action. Audit
            # the trace separately, requiring identical seats and settlements.
            moves.append(tuple(control.pop('picks')))
            controls.update(json.dumps(control, sort_keys=True).encode())
            landlord = control['landlord']
            base = control['reward']
            solo = {r['focal_seat']: r for r in rows[:6] if r['focal_policy'] == 0}
            pair, = [r for r in rows[:6] if r['focal_policy'] == 1 and r['focal_seat'] == landlord]
            for i, key in enumerate(('landlord', 'farmer_down', 'farmer_up')):
                seat = (landlord + i) % 3
                values[key].append(solo[seat]['reward'][seat] - base[seat])
            # The same external landlord faces two identical students. Zero-sum
            # scoring gives the farmers' mean even with asymmetric doubles.
            score = pair['reward'][landlord]
            values['per_farmer_pair'].append((base[landlord] - score) / 2)
            values['pair_win_pp'].append(100 * ((score < 0) - (base[landlord] < 0)))
            values['pair_raw'].append(-score / 2)
    return {k: np.asarray(v) for k, v in values.items()}, controls.hexdigest(), moves


def compare(reference, candidates, resamples=10000, replay=False, roles=False):
    base, initial, seeds = read_scores(reference, replay=replay)
    protocol = _protocol(base)
    if resamples < 1 or (base["seed_source"] == "holdout_file" and resamples < 10000):
        raise ValueError("Insufficient resamples")
    result = dict(protocol=protocol, reference=str(reference), A=base["A"],
                  reference_mean=base["scores"]["mean_diff"], num_seeds=len(initial),
                  seed_list_sha256=seeds, matches_sha256=base["matches_sha256"],
                  replayed=replay, comparisons=[])
    if roles:
        if base['mode'] != 'shared':
            raise ValueError('Paired seat changes require shared bidding')
        before, controls, moves = shared_roles(reference)
        result['reference_roles'] = {k: statistics(v, resamples) for k, v in before.items()}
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
        if roles:
            after, check, other_moves = shared_roles(folder)
            if check != controls:
                raise ValueError('Different all-opponent control settlements or lineups')
            result['comparisons'][-1].update(
                control_trace_differences=[i for i, pair in enumerate(zip(moves, other_moves, strict=True))
                                           if pair[0] != pair[1]],
                roles={k: statistics(v, resamples) for k, v in after.items()},
                paired_roles={k: statistics(v - before[k], resamples) for k, v in after.items()})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Original A vs frozen B")
    parser.add_argument("--candidate", type=Path, required=True, nargs="+", help="New A vs the same B")
    parser.add_argument("--replay", action="store_true", help="Also validate every action and outcome")
    parser.add_argument("--roles", action="store_true", help="Include single seats and both farmers under shared bidding")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    data = compare(args.reference, args.candidate, args.resamples, args.replay, args.roles)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
    for row in data["comparisons"]:
        d = row["paired_change"]
        print(f"{row['candidate']} change={d['mean_diff']:+.5f}, 95% CI={d['ci95']}")


if __name__ == "__main__":
    main()
