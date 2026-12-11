from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BeliefHead(nn.Module):
    """Marginal unknown-card container logits -> [B, 15, 3] (rel1, rel2, hidden bottom)."""

    def __init__(self, trunk_dim: int, hidden_dim: int = 192) -> None:
        super().__init__()
        self.fc1 = nn.Linear(trunk_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, 45, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(h))).reshape(h.shape[0], 15, 3).float()
