"""Audit missed immediate wins in a frozen arena report using public information only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from ddz.cli.arena import read_scores
from ddz.env.finish import provably_maximal
from ddz.train.arena import play_indices, replay, statistics


def inspect_table(row, counts, examples):
    """Return the change in A's table score at its first provable deferral."""
    change = None

    def observe(view, legal, pick, finish, pos):
        nonlocal change
        seat = view.seat
        if row["seat_policy"][seat] != 0:
            return
        counts["opportunities"] += 1
        if legal[pick].n == legal[finish].n:
            return
        counts["deferred"] += 1
        if not provably_maximal(view.cards, legal[finish]):
            return
        counts["provable_deferrals"] += 1
        if change is not None:
            return  # A hypothetical earlier win ends this table immediately.
        terminal = play_indices(row["seed"], row["rule_id"], row["picks"][:pos] + [finish])
        delta = [x - y for x, y in zip(terminal["reward"], row["reward"], strict=True)]
        if terminal["liveness_fault"] or terminal["reward"][seat] <= 0 or delta[seat] < 0:
            raise AssertionError("Invalid finish certificate")
        # In free and shared modes A may be on both sides. Evaluate the same
        # signed focal-seat score as the arena, not the acting seat's gain.
        change = delta[row["focal_seat"]] * (1 if row["focal_policy"] == 0 else -1)
        counts["affected_tables"] += 1
        counts["lost_after_deferring"] += int(row["reward"][seat] < 0)
        counts["lower_personal_score"] += int(delta[seat] > 0)
        counts["signed_table_change"] += change
        if delta[seat] and len(examples) < 25:
            examples.append(dict(seed=row["seed"], focal_seat=row["focal_seat"],
                focal_policy=row["focal_policy"], seat=seat, action_index=pos,
                original=pick, finish=finish, hand=legal[finish].cards_str(),
                reward=row["reward"][seat], immediate=terminal["reward"][seat], change=change))

    replay(row, on_finish=observe)
    return change or 0


def audit(folder):
    meta, _, digest = read_scores(folder)
    if meta["mode"] == "bid":
        raise ValueError("Bid-only reports have a shared play policy")
    if meta["seed_source"] != "development":
        raise ValueError("Use development seeds for diagnostic examples")
    n = 2 if meta["mode"] == "fixed" else 6
    counts = Counter(opportunities=0, deferred=0, provable_deferrals=0, affected_tables=0,
                     lower_personal_score=0, lost_after_deferring=0, signed_table_change=0)
    examples, deltas = [], []
    with (folder / "matches.jsonl").open() as f:
        for line in f:
            primary = json.loads(line)["tables"][:n]
            deltas.append(sum(inspect_table(r, counts, examples) for r in primary) / n)
    return dict(arena=str(folder), A=meta["A"]["sha256"], B=meta["B"]["sha256"],
                matches_sha256=meta["matches_sha256"], seed_list_sha256=digest,
                primary_tables=n * len(deltas), counts=counts, examples=examples,
                counterfactual_change=statistics(deltas, meta["resamples"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arena", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    result = audit(args.arena)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["counts"], result["counterfactual_change"])


if __name__ == "__main__":
    main()
