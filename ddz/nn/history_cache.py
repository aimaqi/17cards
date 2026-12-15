"""Incremental public history for frozen observers in collection and search."""
from __future__ import annotations

import numpy as np
import torch

from ddz.nn.export import PolicyOnly
from ddz.nn.history import IncrementalGruState
from ddz.obs.encoder import expand_hist


class HistoryCache:
    """One immutable policy version per cache. Slots have three independent observers."""

    def __init__(self, policy: PolicyOnly, slots: int):
        self.history = policy.history
        weight = self.history.event_proj.weight
        # The last row is a permanent zero state for a new deal or seat.
        self.zero = 3 * slots
        self.data = weight.new_zeros((self.zero + 1, 2 * self.history.hidden_dim))

    def addresses(self, b: dict, rows) -> torch.Tensor:
        ids = b["slot_ids"][rows] * 3 + b["seats"][rows]
        starts = b["hist_start"][rows]
        prior = np.where(starts == 0, self.zero, ids)
        return torch.from_numpy(np.stack((ids, prior, starts)).astype(np.int64))

    def advance(self, obs, source, count):
        h, h_sum = self.data.index_select(0, source).chunk(2, dim=-1)
        feat = expand_hist(obs.hist, obs.mask, dtype=self.data.dtype)
        state = self.history.advance(IncrementalGruState(h, h_sum, count), feat, obs.mask)
        return self.history.summarize(state), torch.cat((state.h, state.h_sum), dim=-1)

    def update(self, obs, b, rows):
        addr = self.addresses(b, rows).to(self.data.device, non_blocking=True)
        vec, data = self.advance(obs, addr[1], addr[2])
        self.data.index_copy_(0, addr[0], data)
        return vec
