"""Batched greedy duplicate matches. Only the evaluator sees tables from both sides."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.env.env import Env
from ddz.env.finish import guard_picks
from ddz.env.types import ActionKind, ActorBatch, CSR
from ddz.eval.public import fixed_bid
from ddz.nn.model import ArchConfig, Model
from ddz.obs.csr import segment_owner
from ddz.obs.schema import encoder_hash
from ddz.train.faults import LivenessFault

# Bit 63 separates development deals from training, bit 62 reserved for blind seeds.
DEV_BASE = 1 << 63
TABLES = {"free": 6, "shared": 7, "fixed": 5, "bid": 6}
RULES = {"free": "classic_rob_v1", "shared": "classic_rob_v1", "fixed": "dz_fixed_v1",
         "bid": "classic_rob_v1"}
CONTROLS = ("shared", "fixed")


def load_policy(path: Path, device: torch.device, *, expected_sha256: str | None = None):
    data = path.read_bytes()
    fingerprint = sha256(data).hexdigest()
    if expected_sha256 is not None and fingerprint != expected_sha256:
        raise ValueError(f"Policy checksum mismatch in {path}")
    raw = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    if raw.get("encoder_hash") != encoder_hash():
        raise ValueError(f"Encoder mismatch in {path}")
    model = Model(ArchConfig(**raw["arch_cfg"]))
    if raw["schema"] == "ddz_policy_v1.2":
        pol = model.export_policy()
        pol.load_state_dict(raw["model"], strict=True)
    elif raw["schema"] == "ddz_landlord_v1":
        from ddz.nn.landlord import LandlordPolicy
        pol = LandlordPolicy.restore(model.export_policy(), raw)
    elif raw["schema"] == "ddz_joint_v1":
        from ddz.nn.joint import JointModel
        joint = JointModel(model.cfg, landlord_only=raw.get("landlord_only", False))
        joint.load_state_dict(raw["model"], strict=True)
        joint.validate()
        pol = joint.export_policy()
    elif raw["schema"] == "ddz_team_v3":
        from ddz.nn.calibrated import CalibratedTeam
        pol = CalibratedTeam.restore(model.export_policy(), raw)
    elif raw["schema"] == "ddz_team_v2":
        from ddz.nn.landlord_focus import FocusedTeam
        pol = FocusedTeam.restore(model.export_policy(), raw)
    elif raw["schema"] == "ddz_team_v1":
        from ddz.nn.farmers import TeamPolicy
        pol = TeamPolicy.restore(model.export_policy(), raw)
    elif raw["schema"] in ("ddz_ckpt_v1.2", "ddz_ckpt_v1.3", "ddz_ckpt_v1.4", "ddz_ckpt_v1.5"):
        model.load_state_dict(raw["model"], strict=True)
        pol = model.export_policy()
    else:
        raise ValueError(f"Unsupported weights in {path}")
    return pol.to(device).eval(), dict(
        path=str(path), sha256=fingerprint, generation=raw["generation"],
        schema=raw["schema"], trained_rule=raw["rule_id"], trained_rule_spec=raw.get("rule_spec"),
        arch=raw["arch_cfg"], total_rows=raw["total_rows"],
    )


def lineups(seed: int, mode: str):
    """Yield (focal seat, focal policy, three play policies). A=0, B=1."""
    if mode == "fixed":
        env = Env()
        env.reset(seed, RULES[mode])
        landlord = env.landlord
        seats = [landlord]
    else:
        seats = range(3)
    for j in seats:
        for p in (0, 1):
            yield j, p, [p if s == j else 1 - p for s in range(3)]
    if mode == "fixed":
        for j in ((landlord + 1) % 3, (landlord + 2) % 3):
            yield j, 0, [0 if s == j else 1 for s in range(3)]
    if mode in CONTROLS:
        yield -1, -1, [1, 1, 1]  # All-B control for matched single-seat replacements.


def actor_inputs(policy, b: dict, device):
    """Use the same public history window in matches, training forks and ablations."""
    hist, mask = b["hist"], b["mask"]
    if not policy.cfg.uses_gru and hist.shape[1] > 16:
        # Mixed GRU/conv matchup. Retain the last 16 events of each valid prefix.
        idx = (mask.sum(1) - 16).clip(min=0)[:, None] + np.arange(16)
        rows = np.arange(len(mask))[:, None]
        hist, mask = hist[rows, idx], mask[rows, idx]

    def tensor(x):
        return torch.from_numpy(x).to(device, non_blocking=True)

    obs = ActorBatch(tensor(b["cards"]), tensor(b["public"]), tensor(hist), tensor(mask))
    legal = CSR(tensor(b["legal_rec"]), tensor(b["offsets"]))
    return obs, legal


@torch.inference_mode()
def greedy(policy, b: dict, device, bf16: bool, shared_bid: bool):
    # Only the actor fields from EnvPool are passed to the policy.
    if hasattr(policy, "choose"):
        return policy.choose(b)
    obs, legal = actor_inputs(policy, b, device)
    owner = segment_owner(legal.offsets, total_actions=len(legal.rec))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        logits = policy.act_logits(obs, legal, owner=owner)
    # First legal index wins exact ties, like torch.argmax on a single table.
    scores = logits.float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite arena logits")
    starts = b["offsets"][:-1]
    maxima = np.maximum.reduceat(scores, starts)
    candidates = np.where(scores == np.repeat(maxima, np.diff(b["offsets"])),
                          np.arange(len(scores)), len(scores))
    picks = np.minimum.reduceat(candidates, starts) - starts
    if shared_bid:
        rows = b["public"][:, 3] == 0
        picks[rows] = fixed_bid(b)[rows]
    return picks.astype(np.int32)


def _choose(policies, b, mode, device, bf16):
    pid = b["policy_id"]
    if mode == "bid" and pid == 1:
        # Vary only the stage controller. All three seats play cards with A.
        external = hasattr(policies[1], "choose")
        picks = greedy(policies[0], b, device, bf16, external)
        bid = b["public"][:, 3] == 0
        if not external and bid.any():
            picks[bid] = greedy(policies[1], b, device, bf16, False)[bid]
        return picks
    return greedy(policies[pid], b, device, bf16, mode == "shared")


def play_batch(pool, policies, seeds, mode, device, bf16, *, finish_guard=False):
    specs, tags = [], []
    for seed in seeds:
        for seat, pid, seats in lineups(seed, mode):
            specs.append(_ddz_cpp.EpisodeSpec(len(specs), seed, RULES[mode], seats))
            tags.append((seat, pid))
    pool.reset_generation(specs)
    full = any(hasattr(p, "choose") or p.cfg.uses_gru for p in policies)
    while not pool.is_done():
        batches = pool.gather_batches(full, 16)
        if not batches:
            raise RuntimeError("Incomplete arena batch")
        parts = []
        for b in batches:
            local = _choose(policies, b, mode, device, bf16)
            if finish_guard and (b["policy_id"] == 0 or mode == "bid"):
                guard_picks(b, local)
            parts.append(local)
        picks = np.concatenate(parts)
        pool.step_batches(np.concatenate([b["slot_ids"] for b in batches]),
                          np.concatenate([b["seats"] for b in batches]),
                          picks, np.zeros(len(picks), dtype=np.float32))
    results = sorted(pool.episode_results(), key=lambda row: row["episode_id"])
    faults = [r for r in results if r["liveness_fault"]]
    if faults:
        raise LivenessFault(faults)
    if len(results) != len(tags):
        raise RuntimeError("Incomplete arena result set")
    for i, row in enumerate(results):
        if row["episode_id"] != i or sum(row["reward"]) or not all(row["reward"]):
            raise RuntimeError("Invalid arena result")
        row["focal_seat"], row["focal_policy"] = tags[i]
    return results


def play_indices(seed, rule_id, indices, *, on_finish=None, fixed_bidders=()):
    """Replay a table. Optional observers only see public views at possible finishes."""
    env = Env()
    env.reset(seed, rule_id)
    picks = iter(indices)
    calls, declines = [0] * 3, [0] * 3
    pos = 0
    while True:
        actions = {}
        for s in env.pending():
            idx = next(picks, None)
            legal = env.legal(s)
            if type(idx) is not int or not 0 <= idx < len(legal):
                raise ValueError("Invalid replay index")
            actions[s] = legal[idx]
            kind = legal[idx].kind
            if kind >= ActionKind.NO_CALL and s in fixed_bidders:
                # Independent scalar check of the batched public threshold controller.
                hand = env.hand_of(s)
                strength = (int(hand[12]) + 2 * int(hand[13]) + 3 * int(hand[14])
                            + 2 * sum(n == 4 for n in hand[:13]))
                stage, yes = divmod(int(kind) - int(ActionKind.NO_CALL), 2)
                if yes != int(strength >= (4, 6, 7)[stage]):
                    raise ValueError(f"Fixed stage controller mismatch at seed {seed}, action {pos}")
            if kind in (ActionKind.CALL, ActionKind.NO_CALL):
                calls[s] += 1
                declines[s] += int(kind == ActionKind.NO_CALL)
            if on_finish is not None and kind <= ActionKind.ROCKET:
                n = env.hand_size(s)
                finish = next((i for i, a in enumerate(legal) if a.n == n), None)
                if finish is not None:
                    on_finish(env.observe(s, full_history=False, hist_cap=1), legal, idx, finish, pos)
            pos += 1
        result = env.step(actions)
        if result.done or result.liveness_fault:
            if pos != len(indices):
                raise ValueError("Replay length mismatch")
            return dict(reward=result.reward.tolist(), landlord=env.landlord,
                        robs=env.robs, bombs=env.bombs, rockets=env.rockets,
                        spring=result.spring, redeals=env.redeal_count, calls=calls,
                        declines=declines, liveness_fault=result.liveness_fault)


def replay(row: dict, *, on_finish=None, fixed_bidders=()):
    """Validate a stored table using only its seed and local action indices."""
    actual = play_indices(row["seed"], row["rule_id"], row["picks"],
                          on_finish=on_finish, fixed_bidders=fixed_bidders)
    for key, value in actual.items():
        if row[key] != value:
            raise ValueError(f"Replay outcome mismatch for {key} at seed {row['seed']}")


def paired_score(rows, mode):
    """Primary tables only. The all-B and partner controls never enter the main score."""
    n = 2 if mode == "fixed" else 6
    if len(rows) != TABLES[mode]:
        raise ValueError("Incomplete seed cluster")
    seed = rows[0]["seed"]
    for row, (j, pid, seats) in zip(rows, lineups(seed, mode), strict=True):
        if (row["seed"] != seed or row["rule_id"] != RULES[mode] or row["liveness_fault"]
                or (row["focal_seat"], row["focal_policy"], row["seat_policy"]) != (j, pid, seats)):
            raise ValueError("Mismatched seed or lineup")
    if mode in CONTROLS and len({(r["landlord"], r["redeals"]) for r in rows}) != 1:
        raise ValueError("Control tables disagree on landlord")
    return sum((1 if r["focal_policy"] == 0 else -1) * r["reward"][r["focal_seat"]]
               for r in rows[:n]) / n


def statistics(diffs, resamples: int, seed: int = 2026):
    x = np.asarray(diffs, dtype=np.float64)
    if len(x) < 2 or not np.isfinite(x).all() or resamples < 1:
        raise ValueError("Need at least two finite seed scores and one resample")
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    chunk = max(1, 1_000_000 // len(x))
    for i in range(0, resamples, chunk):
        dst = means[i:i + chunk]
        dst[:] = rng.choice(x, size=(len(dst), len(x))).mean(axis=1)
    middle = len(x) // 2
    tail = max(1, int(np.ceil(len(x) * 0.01)))
    return dict(mean_diff=float(x.mean()), ci95=np.percentile(means, [2.5, 97.5]).tolist(),
                seed_std=float(x.std(ddof=1)), max_abs=float(np.abs(x).max()),
                top_abs_1pct_contribution=float(x[np.argsort(abs(x))[-tail:]].sum() / len(x)),
                half_means=[float(x[:middle].mean()), float(x[middle:].mean())],
                resamples=resamples, bootstrap_seed=seed)


class Report:
    def __init__(self, mode):
        self.mode = mode
        self.diffs = []
        self.roles = defaultdict(list)
        self.controls = defaultdict(list)
        self.multiplier_scores = defaultdict(list)
        self.calls = [0, 0]
        self.declines = [0, 0]
        self.deals = 0
        self.tables = 0

    def add(self, rows):
        diff = paired_score(rows, self.mode)
        self.diffs.append(diff)
        n = 2 if self.mode == "fixed" else 6
        for r in rows[:n]:
            j, pid = r["focal_seat"], r["focal_policy"]
            self.tables += 1
            self.deals += 1 + r["redeals"]
            for seat, policy in enumerate(r["seat_policy"]):
                self.calls[policy] += r["calls"][seat]
                self.declines[policy] += r["declines"][seat]
            side = ("A", "B")[pid]
            role = ("landlord", "farmer_down", "farmer_up")[(j - r["landlord"]) % 3]
            score = r["reward"][j]
            self.roles[f"{side}_solo_{role}"].append(score)
            if role == "landlord":
                self.roles[f"{('B', 'A')[pid]}_farmer_pair"].append(-score)
            multiplier = 1 << (r["robs"] + r["bombs"] + r["rockets"] + r["spring"])
            self.multiplier_scores[multiplier].append(score if pid == 0 else -score)
        if self.mode in CONTROLS:
            base = rows[-1]["reward"]
            for r in rows[:-1]:
                if r["focal_policy"] != 0:
                    continue
                j = r["focal_seat"]
                role = ("landlord", "farmer_down", "farmer_up")[(j - r["landlord"]) % 3]
                self.controls[role].append(r["reward"][j] - base[j])
            if self.mode == "fixed":
                j = rows[1]["landlord"]
                self.controls["per_farmer_pair"].append((base[j] - rows[1]["reward"][j]) / 2)
        return diff

    def summary(self, resamples):
        data = statistics(self.diffs, resamples)
        data["primary_tables"] = self.tables
        data["net_per_deal"] = sum(self.diffs) * (self.tables // len(self.diffs)) / self.deals
        data["roles"] = {k: dict(count=len(v), mean=float(np.mean(v)), win_rate=float(np.mean(np.array(v) > 0)))
                         for k, v in self.roles.items()}
        data["single_seat_vs_all_b"] = {k: float(np.mean(v)) for k, v in self.controls.items()}
        data["public_multiplier_contribution"] = {str(k): sum(v) / self.tables for k, v in self.multiplier_scores.items()}
        if self.mode != "fixed":
            data["solo_landlord_rate"] = {side: len(self.roles[f"{side}_solo_landlord"]) * 2 / self.tables
                                          for side in ("A", "B")}
            data["no_call_rate"] = {side: self.declines[p] / self.calls[p] if self.calls[p] else None
                                    for p, side in enumerate(("A", "B"))}
        return data
