from __future__ import annotations

from typing import Tuple

import numpy as np

from ddz import _ddz_search_cpp
from ddz.env.types import Phase, PolicyView


def should_use_endgame(
    view: PolicyView,
    endgame_cards: int = 14,
    single_trigger_cards: int = 4,
    single_max_total: int = 18,
) -> bool:
    """SPEC v1.2 Section 5.2 endgame trigger: total <= 14, or any seat <= 4 and total <= 18."""
    if view.phase != Phase.PLAY:
        return False
    sizes = [int(view.public[23 + r]) for r in range(3)]
    total = sum(sizes)
    if total <= endgame_cards:
        return True
    if min(sizes) <= single_trigger_cards and total <= single_max_total:
        return True
    return False


def solve_endgame_batch(
    view: PolicyView,
    cand_matrix: np.ndarray,
    worlds: np.ndarray,
    deadline_ns: int,
    num_threads: int = 8,
) -> Tuple[bool, np.ndarray, int]:
    """Run C++17 exact Alpha-Beta solver across a batch of worlds under strict deadline.

    Returns (completed, scores[W, K] int64, total_nodes).
    """
    raw = _ddz_search_cpp.solve_endgame_worlds(
        view.seat,
        view.cards,
        view.public,
        view.hist,
        view.mask,
        np.ascontiguousarray(cand_matrix, dtype=np.uint8),
        np.ascontiguousarray(worlds, dtype=np.uint8),
        int(deadline_ns),
        int(num_threads),
    )
    return bool(raw["completed"]), raw["scores"], int(raw["total_nodes"])
