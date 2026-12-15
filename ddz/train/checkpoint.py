from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch

from ddz.env.rules import load_rule_spec
from ddz.nn.export import PolicyOnly
from ddz.obs.schema import encoder_hash
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)


def save_checkpoint(
    path: Path,
    learner: Learner,
    rule_id: str,
    generation: int,
    next_episode_id: int,
    total_rows: int,
    total_episodes: int,
    episodes_per_gen: int,
    extra: dict[str, Any] | None = None,
    *,
    collector: Collector | None = None,
    league: LeaguePool | None = None,
) -> None:
    """Save at a generation boundary. Trainer checkpoints always include both runtime objects."""
    if (collector is None) != (league is None):
        raise ValueError("collector and league must be supplied together")
    payload = {
        "schema": "ddz_ckpt_v1.4",
        "encoder_hash": encoder_hash(),
        "rule_id": rule_id,
        "rule_spec": asdict(load_rule_spec(rule_id)),
        "arch_cfg": asdict(learner.model.cfg),
        "generation": int(generation),
        "next_episode_id": int(next_episode_id),
        "total_rows": int(total_rows),
        "total_episodes": int(total_episodes),
        "episodes_per_gen": int(episodes_per_gen),
        "adv_rms": float(learner.adv_rms),
        "model": learner.model.state_dict(),
        "optimizer": learner.optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(learner.device) if learner.device.type == "cuda" else None,
        "shuffle_rng": learner._rng.bit_generator.state,
        "extra": extra or {},
    }
    if learner.plan is not None:
        payload.update(schema="ddz_ckpt_v1.5", training_plan=asdict(learner.plan))
    if collector is not None and league is not None:
        payload.update(league=league.state_dict(), sample_rng=collector.sample_gen.get_state(),
                       sample_device=collector.device.type, sampler=collector.sampling_options())
    _atomic_torch_save(payload, path)


def save_policy_only(
    path: Path,
    policy: PolicyOnly,
    rule_id: str,
    generation: int,
    total_rows: int,
) -> None:
    """Atomically save Critic-free deployment weights for instant live play/advisor."""
    payload = {
        "schema": "ddz_policy_v1.2",
        "encoder_hash": encoder_hash(),
        "rule_id": rule_id,
        "rule_spec": asdict(load_rule_spec(rule_id)),
        "arch_cfg": asdict(policy.cfg),
        "generation": int(generation),
        "total_rows": int(total_rows),
        "model": policy.state_dict(),
    }
    _atomic_torch_save(payload, path)


def load_checkpoint(
    path: Path | BinaryIO,
    learner: Learner,
    load_optimizer: bool = True,
    *,
    rule_id: str | None = None,
    collector: Collector | None = None,
    league: LeaguePool | None = None,
) -> dict[str, Any]:
    # Keep generator states on CPU. load_state_dict copies model and optimizer tensors to target.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("schema") not in ("ddz_ckpt_v1.2", "ddz_ckpt_v1.3", "ddz_ckpt_v1.4", "ddz_ckpt_v1.5"):
        raise ValueError("Expected training checkpoint, not policy-only weights")
    legacy = ckpt["schema"] == "ddz_ckpt_v1.2"
    if ckpt.get("encoder_hash") != encoder_hash():
        raise ValueError("Checkpoint encoder mismatch")
    if ckpt.get("arch_cfg") != asdict(learner.model.cfg):
        raise ValueError("Checkpoint architecture mismatch")
    if rule_id is not None and ckpt["rule_id"] != rule_id:
        raise ValueError("Checkpoint rule_id mismatch")
    if not legacy and ckpt["rule_spec"] != asdict(load_rule_spec(ckpt["rule_id"])):
        raise ValueError("Checkpoint rule specification mismatch")
    if (collector is None) != (league is None):
        raise ValueError("collector and league must be supplied together")
    plan = None
    if ckpt["schema"] == "ddz_ckpt_v1.5":
        plan = TrainingPlan(**ckpt["training_plan"])
        if plan.start > ckpt["generation"]:
            raise ValueError("Invalid training plan start")
    if collector is not None:
        if ckpt["next_episode_id"] != ckpt["total_episodes"] + 1:
            raise ValueError("Inconsistent checkpoint episode counters")
        if not legacy and ckpt.get("sample_device") != collector.device.type:
            raise ValueError("Missing or incompatible sampling RNG device for resume")
        if ckpt["schema"] in ("ddz_ckpt_v1.4", "ddz_ckpt_v1.5"):
            if not {"long_rng", "interval", "capacity", "milestone_ids", "versions",
                    "initial_id", "challenger_id"} <= ckpt.get("league", {}).keys():
                raise ValueError("Incomplete v1.4 league")
            collector.configure_sampling(ckpt.get("sampler", {}), learner.model.cfg.uses_gru)
    learner.model.load_state_dict(ckpt["model"], strict=True)
    if plan:
        learner.configure_plan(plan)
    else:
        learner.plan = None
    learner.adv_rms = float(ckpt["adv_rms"])
    if not load_optimizer:
        return ckpt
    learner.optimizer.load_state_dict(ckpt["optimizer"])
    if not legacy:
        learner._rng.bit_generator.state = ckpt["shuffle_rng"]
    if collector is not None and league is not None:
        if legacy:
            # v1.2 has no independent streams or opponent snapshots. Domain-separate
            # migration from a fresh run and from other legacy generation boundaries.
            streams = np.random.SeedSequence([league.seed, ckpt["next_episode_id"], 13]).spawn(3)
            league._rng = np.random.default_rng(streams[0])
            learner._rng = np.random.default_rng(streams[1])
            collector.sample_gen.manual_seed(int(streams[2].generate_state(1, dtype=np.uint64)[0]))
            league.add_anchor(learner.publish(), generation=ckpt["generation"])
        else:
            league.load_state_dict(ckpt["league"], learner.publish())
            collector.sample_gen.set_state(ckpt["sample_rng"])
    torch.set_rng_state(ckpt["torch_rng"])
    if learner.device.type == "cuda" and ckpt["cuda_rng"] is not None:
        torch.cuda.set_rng_state(ckpt["cuda_rng"], device=learner.device)
    return ckpt
