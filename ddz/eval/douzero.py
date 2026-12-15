"""Batched FP32 inference through the pinned upstream DouZero networks."""
from __future__ import annotations

import runpy

import numpy as np
import torch

from ddz.eval import assets, public
from ddz.eval.assets import ROLES


def cards54(counts):
    """Upstream _cards2array with arbitrary leading dimensions."""
    bits = counts[..., :13, None] > np.arange(4, dtype=np.uint8)
    return np.concatenate((bits.reshape(*counts.shape[:-1], 52), counts[..., 13:15]), axis=-1)


def features(b, rows, role):
    """Return (z_batch, x_batch, CSR starts) in the supplied rows' legal order."""
    cards = b["cards"][rows]
    pub = b["public"][rows]
    rel = (-ROLES.index(role)) % 3
    if not (pub[:, 3].all() and pub[:, 15 + rel].all()):
        raise ValueError("Invalid DouZero role")
    history = b["hist"]
    # Bid / double records have zero card counts and occur before all plays.
    indices = b["mask"][rows].sum(1, dtype=np.int64)[:, None] + np.arange(-15, 0)
    if history.shape[1]:
        tail = history[rows[:, None], indices.clip(min=0), :15]
        tail[indices < 0] = 0
    else:
        tail = np.zeros((len(rows), 15, 15), dtype=np.uint8)
    z = cards54(tail)
    planes = cards54(cards)
    x = [planes[:, 0], planes[:, 6]]

    def left(seat, n):
        return pub[:, 23 + seat, None] == np.arange(1, n + 1)

    if rel == 0:
        x.extend((planes[:, 5], planes[:, 3], planes[:, 2], left(2, 17), left(1, 17)))
    else:
        partner = 3 - rel
        x.extend((planes[:, 1 + rel], planes[:, 1 + partner], planes[:, 5],
                  z[:, rel - 3], z[:, partner - 3], left(rel, 20), left(partner, 17)))
    x.append(pub[:, 36:38].sum(1)[:, None] == np.arange(15))
    offsets = b["offsets"]
    sizes = offsets[rows + 1] - offsets[rows]
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    owner = np.repeat(np.arange(len(rows)), sizes)
    actions = offsets[rows][owner] + np.arange(len(owner)) - starts[owner]
    x = np.concatenate((np.concatenate(x, axis=1)[owner], cards54(b["legal_rec"][actions, :15])), axis=1)
    return z.reshape(-1, 5, 162)[owner], x, starts


class DouZero:
    def __init__(self, name, device):
        if name not in ("douzero-wp", "douzero-adp"):
            raise ValueError(name)
        paths, self.meta = assets.weights(name)
        self.meta.update(source=assets.use_douzero(), precision="fp32", device=str(device))
        # Import the upstream networks without loading its distributed trainer.
        model_dict = runpy.run_path(str(assets.ROOT / "DouZero/douzero/dmc/models.py"))["model_dict"]

        self.models = {}
        self.device = device
        for role, path in paths.items():
            model = model_dict[role]()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            self.models[role] = model.to(device).eval()

    @torch.inference_mode()
    def values(self, role, z, x):
        def tensor(a):
            return torch.from_numpy(a).to(self.device, dtype=torch.float32, non_blocking=True)
        model = self.models[role]
        scores = model(tensor(z), tensor(x), return_value=True)["values"].flatten().cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Invalid DouZero scores")
        return scores

    def choose(self, b):
        picks = public.fixed_bid(b)
        # Single-legal PLAY decisions are already 0. Calls only use our hand.
        active = (b["public"][:, 3] == 1) & (np.diff(b["offsets"]) > 1)
        for pos, role in enumerate(ROLES):
            rows = np.flatnonzero(active & (b["public"][:, 15 + (-pos % 3)] == 1))
            if not len(rows):
                continue
            z, x, starts = features(b, rows, role)
            scores = self.values(role, z, x)
            maxima = np.maximum.reduceat(scores, starts)
            best = scores == np.repeat(maxima, np.diff(np.append(starts, len(scores))))
            indices = np.where(best, np.arange(len(scores)), len(scores))
            picks[rows] = np.minimum.reduceat(indices, starts) - starts
        return picks
