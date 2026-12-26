"""Shared P6 actor components. All seats and phases use the same public state."""
from __future__ import annotations

import torch
from torch import nn

from ddz.env.types import NUM_RANKS
from ddz.nn.policy import StateTrunk
from ddz.obs.schema import ACTION_FLOAT_DIM, CARDS_DIM


class RoleTrunk(StateTrunk):
    """Condition the shared representation on the relative landlord seat."""

    def __init__(self, in_dim: int, trunk_dim: int, num_res_blocks: int) -> None:
        super().__init__(in_dim, trunk_dim, num_res_blocks)
        self.norm = nn.LayerNorm(trunk_dim)
        self.role_affine = nn.Linear(3, 2 * trunk_dim, bias=False)
        nn.init.normal_(self.role_affine.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(super().forward(x))
        # public[15:18] is one-hot after assignment and all zeros during bidding.
        role = x[:, CARDS_DIM + 15:CARDS_DIM + 18]
        gain, bias = self.role_affine(role).chunk(2, dim=-1)
        return h * (1 + gain) + bias


class UnifiedPlayHead(nn.Module):
    """Score each legal action and the resulting hand as a single candidate."""

    use_hand_after = True

    def __init__(self, trunk_dim: int, action_dim: int, hand_after_dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(trunk_dim, action_dim)
        self.candidate = nn.Sequential(
            nn.Linear(ACTION_FLOAT_DIM + NUM_RANKS, hand_after_dim),
            nn.SiLU(),
            nn.Linear(hand_after_dim, action_dim),
        )
        self.scale = action_dim ** -0.5

    def forward(self, h: torch.Tensor, owner: torch.Tensor, action_feat: torch.Tensor,
                rem_feat: torch.Tensor) -> torch.Tensor:
        q = self.query(h)[owner]
        e = self.candidate(torch.cat((action_feat, rem_feat), dim=-1))
        return (q * e).sum(dim=-1, dtype=torch.float32) * self.scale
