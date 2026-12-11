from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ddz import _ddz_cpp
from ddz.env.types import (
    ACTION_REC_BYTES,
    CARDS_PLANES,
    HIST_EVENT_BYTES,
    NUM_RANKS,
    PUBLIC_BYTES,
    Action,
    ActorBatch,
    CSR,
    PolicyView,
    PrivateLabel,
)


class Encoder:
    """SPEC v1.2 Encoder converting PolicyView/PrivateLabel/Action batches into raw uint8 tensors."""

    def actor(
        self,
        views: Sequence[PolicyView],
        full_history: bool = True,
        conv_window: int = 16,
    ) -> ActorBatch:
        B = len(views)
        if B == 0:
            raise ValueError("views must be non-empty")

        cards = np.empty((B, CARDS_PLANES, NUM_RANKS), dtype=np.uint8)
        public = np.empty((B, PUBLIC_BYTES), dtype=np.uint8)

        if full_history:
            H = max(1, max(v.hist_len for v in views))
        else:
            H = conv_window

        hist = np.zeros((B, H, HIST_EVENT_BYTES), dtype=np.uint8)
        mask = np.zeros((B, H), dtype=np.bool_)

        for i, v in enumerate(views):
            cards[i] = v.cards
            public[i] = v.public
            L = v.hist_len
            if L > 0:
                if full_history:
                    take = min(L, H)
                    hist[i, :take] = v.hist[:take]
                    mask[i, :take] = True
                else:
                    take = min(L, conv_window)
                    start = L - take
                    hist[i, :take] = v.hist[start:L]
                    mask[i, :take] = True

        return ActorBatch(
            cards=torch.from_numpy(cards),
            public=torch.from_numpy(public),
            hist=torch.from_numpy(hist),
            mask=torch.from_numpy(mask),
        )

    def critic(self, labels: Sequence[PrivateLabel]) -> torch.Tensor:
        B = len(labels)
        if B == 0:
            raise ValueError("labels must be non-empty")
        priv = np.empty((B, 3, NUM_RANKS), dtype=np.uint8)
        for i, lbl in enumerate(labels):
            priv[i] = lbl.private
        return torch.from_numpy(priv)

    def actions(self, rows: Sequence[Sequence[Action]]) -> CSR:
        B = len(rows)
        offsets = np.zeros(B + 1, dtype=np.int32)
        total = 0
        for i, row in enumerate(rows):
            if len(row) == 0:
                raise ValueError(f"Row {i} has zero legal actions!")
            total += len(row)
            offsets[i + 1] = total

        rec = np.empty((total, ACTION_REC_BYTES), dtype=np.uint8)
        pos = 0
        for row in rows:
            for a in row:
                rec[pos] = np.frombuffer(a.raw, dtype=np.uint8)
                pos += 1

        return CSR(
            rec=torch.from_numpy(rec),
            offsets=torch.from_numpy(offsets),
        )

    def belief_targets(self, obs: ActorBatch, private: torch.Tensor) -> torch.Tensor:
        """Returns uint8[B, 15, 3] of unknown counts after subtracting hard lower bounds."""
        cards_np = obs.cards.detach().cpu().numpy()
        pub_np = obs.public.detach().cpu().numpy()
        priv_np = private.detach().cpu().numpy()
        out = _ddz_cpp.compute_belief_targets_batch(cards_np, pub_np, priv_np)
        return torch.from_numpy(out)


# ============================================================
# Vectorized float expansion helpers (runs on CPU or GPU)
# ============================================================

def expand_cards(cards: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """uint8[B, 7, 15] -> dtype[B, 105], elementwise / 4."""
    return cards.to(dtype).reshape(cards.shape[0], -1) * 0.25


def expand_public(public: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """uint8[B, 109] -> dtype[B, 109] with SPEC Section 2 exact scaling divisors."""
    x = public.to(dtype)
    # Build per-column scale vector cached per (device, dtype)
    scale = _get_public_scale(x.device, dtype)
    return x * scale


_PUBLIC_SCALE_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_public_scale(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    cached = _PUBLIC_SCALE_CACHE.get(key)
    if cached is not None:
        return cached
    s = torch.ones(PUBLIC_BYTES, dtype=torch.float32)
    s[23:26] = 1.0 / 20.0   # hand sizes / 20
    s[26:29] = 1.0 / 20.0   # non-pass play turns / 20
    s[35] = 1.0 / 3.0       # robs / 3
    s[36] = 1.0 / 13.0      # bombs / 13
    s[106] = 1.0 / 12.0     # table run / 12
    t = s.to(device=device, dtype=dtype)
    _PUBLIC_SCALE_CACHE[key] = t
    return t


def expand_actions(rec: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """uint8[..., 19] -> dtype[..., 54]: counts/4 | onehot(kind,21) | onehot(main,16) | run/12 | n/20."""
    counts = rec[..., :15].to(dtype) * 0.25
    kind_oh = F.one_hot(rec[..., 15].long(), num_classes=21).to(dtype)
    main_oh = F.one_hot(rec[..., 16].long(), num_classes=16).to(dtype)
    run = rec[..., 17:18].to(dtype) * (1.0 / 12.0)
    n = rec[..., 18:19].to(dtype) * (1.0 / 20.0)
    return torch.cat([counts, kind_oh, main_oh, run, n], dim=-1)


def expand_hist(
    hist: torch.Tensor,
    mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """uint8[B, H, 20], bool[B, H] -> dtype[B, H, 57], masked padding strictly zero."""
    act_feat = expand_actions(hist[..., :19], dtype=dtype)
    seat_oh = F.one_hot(hist[..., 19].long().clamp(0, 2), num_classes=3).to(dtype)
    feat = torch.cat([act_feat, seat_oh], dim=-1)
    return feat * mask.unsqueeze(-1).to(dtype)


def expand_private(private: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """uint8[B, 3, 15] -> dtype[B, 45], elementwise / 4."""
    return private.to(dtype).reshape(private.shape[0], -1) * 0.25
