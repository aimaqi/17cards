from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn as nn

from ddz.env.types import ActorBatch, CSR
from ddz.obs.csr import segment_owner
from ddz.obs.encoder import expand_actions, expand_cards, expand_hist, expand_public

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

    def encode(self, obs: ActorBatch) -> torch.Tensor:
        dtype = self.trunk.in_proj.weight.dtype
        h_feat = expand_hist(obs.hist, obs.mask, dtype=dtype)
        hist_vec = self.history(h_feat, obs.mask)
        c_feat = expand_cards(obs.cards, dtype=dtype)
        p_feat = expand_public(obs.public, dtype=dtype)
        return self.trunk(torch.cat([c_feat, p_feat, hist_vec], dim=-1))

    def forward(
        self,
        obs: ActorBatch,
        legal: CSR,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Accepts ONLY (ActorBatch, CSR); returns (logits[A] fp32, belief_logits[B,15,3] fp32)."""
        from ddz.nn.model import compute_rem_cards

        h = self.encode(obs)
        A = legal.rec.shape[0]
        owner = segment_owner(legal.offsets)
        kinds = legal.rec[:, 15].long()
        is_play = kinds <= 14

        out = torch.empty((A,), device=h.device, dtype=torch.float32)

        if is_play.any():
            play_idx = is_play.nonzero(as_tuple=False).squeeze(-1)
            play_owner = owner[play_idx]
            play_rec = legal.rec[play_idx]
            act_feat = expand_actions(play_rec, dtype=h.dtype)
            rem_feat = None
            if self.play_head.use_hand_after:
                rem_feat = compute_rem_cards(obs.cards, play_owner, play_rec[:, :15], dtype=h.dtype)
            out[play_idx] = self.play_head(h, play_owner, act_feat, rem_feat)

        if (~is_play).any():
            bid_idx = (~is_play).nonzero(as_tuple=False).squeeze(-1)
            bid_owner = owner[bid_idx]
            bid_kinds = kinds[bid_idx] - 15
            stage = bid_kinds // 2
            col = bid_kinds % 2
            bid_all = self.bid_head(h)
            out[bid_idx] = bid_all[bid_owner, stage, col]

        belief_logits = self.belief_head(h)
        return out, belief_logits
