from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch

from ddz.env.rules import load_rule_spec
from ddz.nn.export import PolicyOnly
from ddz.nn.joint import JointModel, SCHEMA as JOINT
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
    if isinstance(learner.model, JointModel):
        payload["schema"] = JOINT
        if learner.model.landlord_only:
            payload["landlord_only"] = True
            payload["landlord_anchor"] = learner.landlord_reference is not None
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
        "schema": getattr(policy, "schema", "ddz_policy_v1.2"),
        "encoder_hash": encoder_hash(),
        "rule_id": rule_id,
        "rule_spec": asdict(load_rule_spec(rule_id)),
        "arch_cfg": asdict(policy.cfg),
        "generation": int(generation),
        "total_rows": int(total_rows),
        "model": policy.state_dict(),
    }
    if hasattr(policy, "cover"):
        payload["farmer_cover"] = policy.cover
    if hasattr(policy, "auction"):
        payload["bid_plans"] = None if policy.auction is None else policy.auction.plans
        if policy.auction is not None and policy.auction.strength is not None:
            payload["bid_strength"] = True
    if getattr(policy, "pair", None) is not None:
        payload["pair_plans"] = policy.pair.plans
        if policy.pair.conditional:
            payload["pair_conditional"] = True
        if policy.pair.responses is not None:
            payload["pair_evidence"] = True
        if policy.pair.control is not None:
            payload["pair_control"] = True
        if policy.pair.width != 2:
            payload["pair_width"] = policy.pair.width
    if getattr(policy, "landlord_pair", None) is not None:
        payload["landlord_plans"] = policy.landlord_pair.plans
        if policy.landlord_pair.conditional:
            payload["landlord_conditional"] = True
        if policy.landlord_pair.responses is not None:
            payload["landlord_evidence"] = True
        if policy.landlord_pair.control is not None:
            payload["landlord_control"] = True
        if policy.landlord_pair.pressure is not None:
            payload["landlord_pressure"] = True
        if policy.landlord_pair.regain_only:
            payload["regain_only"] = True
        if policy.landlord_pair.width != 2:
            payload["landlord_width"] = policy.landlord_pair.width
    if getattr(policy, "certified_close", False):
        payload["certified_close"] = True
    if getattr(policy, "recapture", False):
        payload["recapture"] = True
    if getattr(policy, "landlord_chain", False):
        payload["landlord_chain"] = int(policy.landlord_chain)
    if getattr(policy, "bomb_pair", None) is not None:
        payload["bomb_responses"] = True
        payload["multiple_bombs"] = policy.multiple_bombs
        payload["bomb_order_only"] = policy.bomb_order_only
    if getattr(policy, "bomb_guard", None) is not None:
        payload["bomb_guard"] = True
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
    joint = ckpt.get("schema") == JOINT
    if joint != isinstance(learner.model, JointModel):
        raise ValueError("Joint model mismatch. Use --joint only for joint checkpoints")
    if joint and ckpt.get("landlord_only", False) != learner.model.landlord_only:
        raise ValueError("Landlord training mode mismatch")
    if not joint and ckpt.get("schema") not in ("ddz_ckpt_v1.2", "ddz_ckpt_v1.3", "ddz_ckpt_v1.4", "ddz_ckpt_v1.5"):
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
    if ckpt["schema"] == "ddz_ckpt_v1.5" or (joint and "training_plan" in ckpt):
        plan = TrainingPlan(**ckpt["training_plan"])
        if plan.start > ckpt["generation"]:
            raise ValueError("Invalid training plan start")
    if collector is not None:
        if ckpt["next_episode_id"] != ckpt["total_episodes"] + 1:
            raise ValueError("Inconsistent checkpoint episode counters")
        if not legacy and ckpt.get("sample_device") != collector.device.type:
            raise ValueError("Missing or incompatible sampling RNG device for resume")
        if ckpt["schema"] in ("ddz_ckpt_v1.4", "ddz_ckpt_v1.5", JOINT):
            if not {"long_rng", "interval", "capacity", "milestone_ids", "versions",
                    "initial_id", "challenger_id"} <= ckpt.get("league", {}).keys():
                raise ValueError("Incomplete v1.4 league")
            collector.configure_sampling(ckpt.get("sampler", {}), learner.model.cfg.uses_gru)
    learner.model.load_state_dict(ckpt["model"], strict=True)
    if joint:
        learner.model.validate()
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
            if joint and learner.model.landlord_only:
                learner.landlord_reference = None
                if ckpt.get("landlord_anchor"):
                    if league.initial_anchor is None:
                        raise ValueError("Missing original landlord reference")
                    learner.landlord_reference = league.initial_anchor.policy
    torch.set_rng_state(ckpt["torch_rng"])
    if learner.device.type == "cuda" and ckpt["cuda_rng"] is not None:
        torch.cuda.set_rng_state(ckpt["cuda_rng"], device=learner.device)
    return ckpt
