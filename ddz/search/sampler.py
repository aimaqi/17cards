from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from ddz import _ddz_search_cpp
from ddz.env.types import PolicyView


@dataclass(frozen=True)
class SampledWorlds:
    feasible: bool
    used_uniform_fallback: bool
    log_z: float
    worlds: np.ndarray  # uint8 [W, 3, 15]


@dataclass(frozen=True)
class EnumeratedWorlds:
    feasible: bool
    complete: bool
    used_uniform_fallback: bool
    log_z: float
    worlds: np.ndarray  # uint8 [W, 3, 15]
    probs: np.ndarray   # float64 [W]


@dataclass(frozen=True)
class BeliefSummary:
    feasible: bool
    used_uniform_fallback: bool
    # Per relative opponent (1=down, 2=up): expected counts [15], p_any_bomb, p_rocket, p_bj, p_sj, exp_2
    rel1_exp_counts: np.ndarray
    rel2_exp_counts: np.ndarray
    rel1_p_bomb: float
    rel2_p_bomb: float
    rel1_p_rocket: float
    rel2_p_rocket: float
    rel1_p_bj: float
    rel2_p_bj: float
    rel1_p_sj: float
    rel2_p_sj: float
    rel1_exp_2: float
    rel2_exp_2: float


def sample_worlds(
    view: PolicyView,
    beta_15x3: np.ndarray,
    num_worlds: int = 8,
    tau_b: float = 1.0,
    seed: int = 1,
) -> SampledWorlds:
    beta = np.ascontiguousarray(beta_15x3, dtype=np.float32)
    raw = _ddz_search_cpp.belief_sample_worlds(
        view.cards, view.public, beta, float(tau_b), int(num_worlds), int(seed)
    )
    return SampledWorlds(
        feasible=bool(raw["feasible"]),
        used_uniform_fallback=bool(raw["used_uniform_fallback"]),
        log_z=float(raw["log_z"]),
        worlds=raw["worlds"],
    )


def enumerate_worlds(
    view: PolicyView,
    beta_15x3: np.ndarray,
    max_worlds: int = 64,
    tau_b: float = 1.0,
) -> EnumeratedWorlds:
    beta = np.ascontiguousarray(beta_15x3, dtype=np.float32)
    raw = _ddz_search_cpp.belief_enumerate_worlds(
        view.cards, view.public, beta, float(tau_b), int(max_worlds)
    )
    return EnumeratedWorlds(
        feasible=bool(raw["feasible"]),
        complete=bool(raw["complete"]),
        used_uniform_fallback=bool(raw["used_uniform_fallback"]),
        log_z=float(raw["log_z"]),
        worlds=raw["worlds"],
        probs=raw["probs"],
    )


def joint_nll(
    view: PolicyView,
    private_3x15: np.ndarray,
    beta_15x3: np.ndarray,
    tau_b: float = 1.0,
) -> float:
    beta = np.ascontiguousarray(beta_15x3, dtype=np.float32)
    priv = np.ascontiguousarray(private_3x15, dtype=np.uint8)
    return float(_ddz_search_cpp.belief_joint_nll(view.cards, view.public, priv, beta, float(tau_b)))


def summarize_belief(
    view: PolicyView,
    beta_15x3: np.ndarray,
    num_worlds: int = 128,
    tau_b: float = 1.0,
    seed: int = 2026,
    posterior=None,
) -> BeliefSummary:
    """Summarize joint constrained belief distribution for Advisor card-counting HUD."""
    samp = (posterior.sample(num_worlds, seed) if posterior is not None else
            sample_worlds(view, beta_15x3, num_worlds=num_worlds, tau_b=tau_b, seed=seed))
    if not samp.feasible or samp.worlds.shape[0] == 0:
        z = np.zeros(15, dtype=np.float32)
        return BeliefSummary(False, samp.used_uniform_fallback, z, z, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    w1 = samp.worlds[:, 0, :]  # [W, 15] rel seat 1 (down)
    w2 = samp.worlds[:, 1, :]  # [W, 15] rel seat 2 (up)

    return BeliefSummary(
        feasible=True,
        used_uniform_fallback=samp.used_uniform_fallback,
        rel1_exp_counts=w1.mean(axis=0).astype(np.float32),
        rel2_exp_counts=w2.mean(axis=0).astype(np.float32),
        rel1_p_bomb=float((w1[:, :13] == 4).any(axis=1).mean()),
        rel2_p_bomb=float((w2[:, :13] == 4).any(axis=1).mean()),
        rel1_p_rocket=float(((w1[:, 13] >= 1) & (w1[:, 14] >= 1)).mean()),
        rel2_p_rocket=float(((w2[:, 13] >= 1) & (w2[:, 14] >= 1)).mean()),
        rel1_p_bj=float((w1[:, 14] >= 1).mean()),
        rel2_p_bj=float((w2[:, 14] >= 1).mean()),
        rel1_p_sj=float((w1[:, 13] >= 1).mean()),
        rel2_p_sj=float((w2[:, 13] >= 1).mean()),
        rel1_exp_2=float(w1[:, 12].mean()),
        rel2_exp_2=float(w2[:, 12].mean()),
    )
