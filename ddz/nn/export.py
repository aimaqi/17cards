from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn as nn

from ddz.env.types import ActorBatch, CSR
from ddz.obs.csr import segment_owner
from ddz.obs.encoder import expand_actions, expand_cards, expand_hist, expand_public

TEAM_SCHEMAS = ("ddz_team_v1", "ddz_team_v2", "ddz_team_v3")
SPECIALIST_SCHEMAS = ("ddz_landlord_v1", *TEAM_SCHEMAS, "ddz_joint_v1")

if TYPE_CHECKING:
    from ddz.nn.model import ArchConfig, Model


class PolicyOnly(nn.Module):
    """Deployment/search policy stripped of Critic parameters (SPEC Section 2 & 6)."""

    def __init__(
        self,
        cfg: ArchConfig,
        history: nn.Module,
        trunk: nn.Module,
        play_head: nn.Module,
        bid_head: nn.Module,
        belief_head: nn.Module,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.history = history
        self.trunk = trunk
        self.play_head = play_head
        self.bid_head = bid_head
        self.belief_head = belief_head

    @classmethod
    def from_model(cls, model: Model) -> PolicyOnly:
        obj = cls(
            cfg=model.cfg,
            history=copy.deepcopy(model.history),
            trunk=copy.deepcopy(model.trunk),
            play_head=copy.deepcopy(model.play_head),
            bid_head=copy.deepcopy(model.bid_head),
            belief_head=copy.deepcopy(model.belief_head),
        )
        obj.eval()
        return obj

    def encode(self, obs: ActorBatch, hist_vec: torch.Tensor | None = None) -> torch.Tensor:
        dtype = self.trunk.in_proj.weight.dtype
        if hist_vec is None:
            h_feat = expand_hist(obs.hist, obs.mask, dtype=dtype)
            hist_vec = self.history(h_feat, obs.mask)
        c_feat = expand_cards(obs.cards, dtype=dtype)
        p_feat = expand_public(obs.public, dtype=dtype)
        return self.trunk(torch.cat([c_feat, p_feat, hist_vec], dim=-1))

    def _logits_from_h(
        self,
        h: torch.Tensor,
        cards: torch.Tensor,
        legal: CSR,
        owner: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from ddz.nn.model import compute_rem_cards

        if owner is None:
            owner = segment_owner(legal.offsets, total_actions=legal.rec.shape[0])
        kinds = legal.rec[:, 15].long()
        is_play = kinds <= 14

        act_feat = expand_actions(legal.rec, dtype=h.dtype)
        rem_feat = None
        if self.play_head.use_hand_after:
            rem_feat = compute_rem_cards(cards, owner, legal.rec[:, :15], dtype=h.dtype, check=False)
        play_scores = self.play_head(h, owner, act_feat, rem_feat)

        bid_k = (kinds - 15).clamp(0, 5)
        bid_all = self.bid_head(h)
        bid_scores = bid_all[owner, bid_k // 2, bid_k % 2]
        return torch.where(is_play, play_scores, bid_scores)

    def act_logits(
        self,
        obs: ActorBatch,
        legal: CSR,
        owner: torch.Tensor | None = None,
        *,
        hist_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fast self-play path skipping belief_head when only action logits are needed."""
        h = self.encode(obs, hist_vec)
        return self._logits_from_h(h, obs.cards, legal, owner=owner)

    def forward(
        self,
        obs: ActorBatch,
        legal: CSR,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Accepts ONLY (ActorBatch, CSR); returns (logits[A] fp32, belief_logits[B,15,3] fp32)."""
        h = self.encode(obs)
        out = self._logits_from_h(h, obs.cards, legal)
        belief_logits = self.belief_head(h)
        return out, belief_logits
