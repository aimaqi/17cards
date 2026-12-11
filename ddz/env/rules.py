from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml

from ddz.env.types import (
    KIND_CN_NAMES,
    KIND_NAMES,
    NUM_RANKS,
    NUM_VALUE_BINS,
    RANK_NAMES,
)

DECK_COUNTS: Tuple[int, ...] = (4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1)

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

_RANK_ALIASES: Dict[str, int] = {
    "3": 0, "4": 1, "5": 2, "6": 3, "7": 4, "8": 5, "9": 6,
    "10": 7, "T": 7, "0": 7,
    "J": 8, "Q": 9, "K": 10, "A": 11, "2": 12,
    "SJ": 13, "X": 13, "小王": 13, "小": 13,
    "BJ": 14, "D": 14, "大王": 14, "大": 14,
}


@dataclass(frozen=True)
class RuleSpec:
    rule_id: str
    rule_index: int
    has_auction: bool
    has_double: bool
    has_spring: bool
    allow_dup_airplane_single_wings: bool
    score_scale: float
    entropy_coef: float
    redeal_target: str
    max_redeals: int
    client_match_status: str


def load_rule_spec(rule_id: str, config_dir: Path | None = None) -> RuleSpec:
    base = config_dir or _CONFIG_DIR
    path = base / f"{rule_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Rule config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return RuleSpec(
        rule_id=str(raw["rule_id"]),
        rule_index=int(raw["rule_index"]),
        has_auction=bool(raw["has_auction"]),
        has_double=bool(raw["has_double"]),
        has_spring=bool(raw["has_spring"]),
        allow_dup_airplane_single_wings=bool(raw.get("allow_dup_airplane_single_wings", False)),
        score_scale=float(raw["score_scale"]),
        entropy_coef=float(raw["entropy_coef"]),
        redeal_target=str(raw.get("redeal_target", "zero_bootstrap")),
        max_redeals=int(raw.get("max_redeals", 64)),
        client_match_status=str(raw.get("client_match_status", "unverified")),
    )


def value_support() -> np.ndarray:
    """85-element sorted int64 discrete value support Z (SPEC v1.2 Section 1.3)."""
    vals = [0]
    for k in range(22):
        v = 1 << k
        vals.append(v)
        vals.append(-v)
    for k in range(20):
        v = 3 << k
        vals.append(v)
        vals.append(-v)
    arr = np.unique(np.asarray(vals, dtype=np.int64))
    assert arr.shape == (NUM_VALUE_BINS,)
    return arr


_VALUE_SUPPORT = value_support()
_SCORE_TO_BIN: Dict[int, int] = {int(v): i for i, v in enumerate(_VALUE_SUPPORT.tolist())}


def score_to_bin(score: int) -> int:
    if score not in _SCORE_TO_BIN:
        raise ValueError(f"Score {score} is not in 85-bin discrete support Z")
    return _SCORE_TO_BIN[score]


def parse_cards_text(text: str) -> np.ndarray:
    """Parse user card text like '33345', '10 J Q K A', or 'sj bj' into uint8[15]."""
    counts = np.zeros(NUM_RANKS, dtype=np.uint8)
    s = text.strip().upper()
    if not s:
        return counts
    # Support space/comma separated tokens OR compact strings like "33345678K"
    tokens = s.replace(",", " ").split()
    if len(tokens) > 1 or any(t in _RANK_ALIASES for t in tokens):
        for tok in tokens:
            if tok in _RANK_ALIASES:
                counts[_RANK_ALIASES[tok]] += 1
            else:
                # Fall back to scanning characters inside token (e.g. "33310")
                _scan_compact(tok, counts)
    else:
        _scan_compact(s, counts)
    return counts


def _scan_compact(tok: str, counts: np.ndarray) -> None:
    i = 0
    n = len(tok)
    while i < n:
        if i + 2 <= n and tok[i : i + 2] in ("10", "SJ", "BJ", "小王", "大王"):
            counts[_RANK_ALIASES[tok[i : i + 2]]] += 1
            i += 2
        elif tok[i] in _RANK_ALIASES:
            counts[_RANK_ALIASES[tok[i]]] += 1
            i += 1
        else:
            raise ValueError(f"Unrecognized card token near '{tok[i:]}' in '{tok}'")
