from __future__ import annotations

import hashlib

# Bump whenever binary ABI or float expansion semantics change (SPEC Section 2)
ENCODER_SCHEMA_VERSION = "ddz_obs_v1.2"

CARDS_DIM = 7 * 15      # 105
PUBLIC_DIM = 109
ACTOR_STATIC_DIM = CARDS_DIM + PUBLIC_DIM  # 214
ACTION_FLOAT_DIM = 15 + 21 + 16 + 1 + 1    # 54
HIST_EVENT_FLOAT_DIM = ACTION_FLOAT_DIM + 3  # 57
PRIVATE_DIM = 3 * 15    # 45


def encoder_hash() -> str:
    spec = (
        f"{ENCODER_SCHEMA_VERSION}|cards={CARDS_DIM}|pub={PUBLIC_DIM}|"
        f"act={ACTION_FLOAT_DIM}|hist={HIST_EVENT_FLOAT_DIM}|priv={PRIVATE_DIM}"
    )
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()[:16]
