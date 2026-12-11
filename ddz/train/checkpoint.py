from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from typing import Any, Dict

import torch

from ddz.nn.export import PolicyOnly
from ddz.nn.model import ArchConfig, Model
from ddz.obs.schema import encoder_hash
from ddz.train.learner import Learner


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(path))


def save_checkpoint(
    path: Path,
    learner: Learner,
    rule_id: str,
    generation: int,
    next_episode_id: int,
    total_rows: int,
    total_episodes: int,
    episodes_per_gen: int,
    extra: Dict[str, Any] | None = None,
) -> None:
    """Atomically save full resumable training state (SPEC Section 4.2)."""
    payload: Dict[str, Any] = {
        "schema": "ddz_ckpt_v1.2",
        "encoder_hash": encoder_hash(),
        "rule_id": rule_id,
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
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "extra": extra or {},
    }
    _atomic_torch_save(payload, path)


def save_policy_only(
    path: Path,
    policy: PolicyOnly,
    rule_id: str,
    generation: int,
    total_rows: int,
) -> None:
    """Atomically save Critic-free deployment weights for instant live play/advisor."""
    payload: Dict[str, Any] = {
        "schema": "ddz_policy_v1.2",
        "encoder_hash": encoder_hash(),
        "rule_id": rule_id,
        "arch_cfg": asdict(policy.cfg),
        "generation": int(generation),
        "total_rows": int(total_rows),
        "model": policy.state_dict(),
    }
    _atomic_torch_save(payload, path)


def load_checkpoint(
    path: Path,
    learner: Learner,
    load_optimizer: bool = True,
) -> Dict[str, Any]:
    ckpt = torch.load(str(path), map_location=learner.device, weights_only=False)
    learner.model.load_state_dict(ckpt["model"], strict=True)
    if load_optimizer and "optimizer" in ckpt:
        learner.optimizer.load_state_dict(ckpt["optimizer"])
    if "adv_rms" in ckpt:
        learner.adv_rms = float(ckpt["adv_rms"])
    return ckpt
