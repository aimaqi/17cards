from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ddz.obs.schema import ACTION_FLOAT_DIM


class PreLNResBlock(nn.Module):
    """Pre-LayerNorm residual MLP block: h + W2(SiLU(W1(LN(h))))."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim, elementwise_affine=True)
        self.w1 = nn.Linear(dim, dim, bias=True)
        self.w2 = nn.Linear(dim, dim, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.w2(F.silu(self.w1(self.ln(h))))


class StateTrunk(nn.Module):
    def __init__(self, in_dim: int, trunk_dim: int, num_res_blocks: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, trunk_dim, bias=True)
        self.blocks = nn.ModuleList([PreLNResBlock(trunk_dim) for _ in range(num_res_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        return h


class PlayHead(nn.Module):
    """Lightweight dot64 scorer with optional zero-initialized hand_after residual correction."""

    def __init__(
        self,
        trunk_dim: int,
        action_dim: int = 64,
        use_hand_after: bool = True,
        hand_after_dim: int = 64,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.use_hand_after = use_hand_after
        self.q_proj = nn.Linear(trunk_dim, action_dim, bias=True)
        self.a_fc1 = nn.Linear(ACTION_FLOAT_DIM, action_dim, bias=True)
        self.a_fc2 = nn.Linear(action_dim, action_dim, bias=True)

        if use_hand_after:
            # Input: [q (64), e (64), rem (15)] = 143
            self.ha_fc1 = nn.Linear(action_dim * 2 + 15, hand_after_dim, bias=True)
            self.ha_fc2 = nn.Linear(hand_after_dim, 1, bias=True)
            nn.init.zeros_(self.ha_fc2.weight)
            nn.init.zeros_(self.ha_fc2.bias)

    def embed_actions(self, action_feat: torch.Tensor) -> torch.Tensor:
        """Pure action-only embedding e[A, 64] (cacheable by action & weight version)."""
        return self.a_fc2(F.silu(self.a_fc1(action_feat)))

    def forward(
        self,
        h: torch.Tensor,
        owner: torch.Tensor,
        action_feat: torch.Tensor,
        rem_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return FP32 play logits [A_play]."""
        q_all = self.q_proj(h)            # [B, 64]
        q = q_all[owner]                  # [A_play, 64]
        e = self.embed_actions(action_feat)  # [A_play, 64]
        score = (q * e).sum(dim=-1).float() * (1.0 / 8.0)

        if self.use_hand_after:
            if rem_feat is None:
                raise ValueError("rem_feat is required when use_hand_after=True")
            ha_in = torch.cat([q, e, rem_feat.to(q.dtype)], dim=-1)
            delta = self.ha_fc2(F.silu(self.ha_fc1(ha_in))).squeeze(-1).float()
            score = score + delta
        return score


class BidHead(nn.Module):
    """CALL / ROB / DOUBLE binary logits head -> [B, 3, 2] (cols: NO, YES)."""

    def __init__(self, trunk_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(trunk_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, 6, bias=True)

    def zero_init_output(self) -> None:
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(h))).reshape(h.shape[0], 3, 2).float()
