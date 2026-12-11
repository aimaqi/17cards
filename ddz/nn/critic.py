from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ddz.env.rules import value_support
from ddz.obs.encoder import expand_private
from ddz.obs.schema import PRIVATE_DIM


class CentralizedCritic(nn.Module):
    """Training-only 85-bin distributional value head over exact raw-score support Z.

    SPEC v1.2 Section 1.3:
    - Receives stopgrad(h) concatenated with private 45-dim hand features.
    - Symmetric fixed prior offset -2*log(max(1, |z|)) + zero-initialized final layer -> V_init == 0.
    """

    def __init__(
        self,
        trunk_dim: int,
        hidden_dims: Sequence[int] = (384, 256),
        num_bins: int = 85,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = trunk_dim + PRIVATE_DIM
        for hd in hidden_dims:
            layers.append(nn.Linear(in_d, int(hd), bias=True))
            layers.append(nn.SiLU())
            in_d = int(hd)
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(in_d, num_bins, bias=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        sup = torch.from_numpy(value_support()).float()
        if sup.shape[0] != num_bins:
            raise ValueError(f"Expected {num_bins} value bins, got {sup.shape[0]}")
        prior_bias = -2.0 * torch.log(sup.abs().clamp_min(1.0))
        self.register_buffer("support_z", sup, persistent=False)
        self.register_buffer("prior_bias", prior_bias, persistent=False)

    def forward(
        self,
        h: torch.Tensor,
        private: torch.Tensor,
        score_scale: float = 16.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (log_probs [B, 85] fp32, scaled expectation [B] fp32)."""
        priv_feat = expand_private(private, dtype=h.dtype)
        inp = torch.cat([h.detach(), priv_feat], dim=-1)
        logits = self.out(self.mlp(inp)).float() + self.prior_bias
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        expectation = (probs * self.support_z).sum(dim=-1) / float(score_scale)
        return log_probs, expectation
