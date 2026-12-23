from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from ddz.env.types import Action, ActionKind


@dataclass(frozen=True)
class SelectedCandidates:
    actions: Tuple[Action, ...]
    legal_indices: Tuple[int, ...]
    prior_probs: np.ndarray     # float32 [K], probability under full legal softmax
    prior_logits: np.ndarray    # float32 [K]
    matrix: np.ndarray          # uint8 [K, 19] ready for C++ search


def select_root_candidates(
    legal: Sequence[Action],
    logits: np.ndarray,
    my_hand_size: int,
    width: int,
    preferred: Sequence[int] = (),
) -> SelectedCandidates:
    """SPEC Section 5.3 mandatory root candidate recall.

    Always includes (deduplicated by canonical Action.key, keeping a_0 at index 0):
      1. Pure-policy top-1 a_0
      2. ALL 1-shot hand-emptying plays (a.n == my_hand_size)
      3. Legal PASS (if present)
      4. Highest-prior legal bare BOMB and legal ROCKET (if present)
      5. Optional tactical indices, then remaining top-prior legal moves up to `max(width, len(mandatory))`.
    """
    n_leg = len(legal)
    if n_leg == 0:
        raise ValueError("legal must be non-empty")

    logits_f = np.asarray(logits, dtype=np.float64)
    shifted = logits_f - logits_f.max()
    probs_f = np.exp(shifted)
    probs_f /= probs_f.sum()

    # Deterministic tie-breaking: descending logit, then ascending canonical action key
    order = sorted(range(n_leg), key=lambda i: (-float(logits_f[i]), legal[i].key))
    a0_idx = order[0]

    selected_idx: List[int] = []
    seen_keys = set()

    def _add(i: int) -> None:
        k = legal[i].key
        if k not in seen_keys:
            seen_keys.add(k)
            selected_idx.append(i)

    # 1. Pure-policy top-1 (guaranteed slot 0!)
    _add(a0_idx)

    # 2. All 1-shot winning declarations
    for i in order:
        if legal[i].n == my_hand_size and my_hand_size > 0:
            _add(i)

    # 3. Legal PASS
    for i in order:
        if legal[i].kind == ActionKind.PASS:
            _add(i)
            break

    # 4. Highest-prior bare BOMB and ROCKET
    for i in order:
        if legal[i].kind == ActionKind.BOMB:
            _add(i)
            break
    for i in order:
        if legal[i].kind == ActionKind.ROCKET:
            _add(i)
            break

    # 5. Fill remaining slots up to width (never truncate mandatory items)
    target_k = min(n_leg, max(int(width), len(selected_idx)))
    for i in preferred:
        if len(selected_idx) >= target_k:
            break
        _add(i)
    for i in order:
        if len(selected_idx) >= target_k:
            break
        _add(i)

    acts = tuple(legal[i] for i in selected_idx)
    mat = np.stack([np.frombuffer(a.raw, dtype=np.uint8) for a in acts], axis=0)
    return SelectedCandidates(
        actions=acts,
        legal_indices=tuple(selected_idx),
        prior_probs=probs_f[selected_idx].astype(np.float32),
        prior_logits=logits_f[selected_idx].astype(np.float32),
        matrix=np.ascontiguousarray(mat, dtype=np.uint8),
    )
