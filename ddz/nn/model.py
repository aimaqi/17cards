from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import yaml

from ddz.env.types import ActorBatch, CSR
from ddz.nn.belief import BeliefHead
from ddz.nn.critic import CentralizedCritic
from ddz.nn.export import PolicyOnly
from ddz.nn.history import Conv16History, GruFullHistory
from ddz.nn.policy import BidHead, PlayHead, StateTrunk
from ddz.obs.csr import segment_owner
from ddz.obs.encoder import expand_actions, expand_cards, expand_hist, expand_public
from ddz.obs.schema import ACTOR_STATIC_DIM

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


@dataclass(frozen=True)
class ArchConfig:
    arch_profile: str
    history_id: str          # e.g. "gru256_full", "gru128_full", "conv16_128"
    play_head: str           # e.g. "hand_after_unified_v1", "hand_after64", "dot64"
    history_dim: int
    trunk_dim: int
    num_res_blocks: int
    action_dim: int
    hand_after_dim: int
    bid_hidden: int
    belief_hidden: int
    critic_hidden: Tuple[int, ...]
    num_value_bins: int = 85

    @property
    def uses_gru(self) -> bool:
        return self.history_id.startswith("gru")

    @property
    def uses_hand_after(self) -> bool:
        return self.play_head.startswith("hand_after")


def load_arch_config(arch_profile: str = "large_v1", config_dir: Path | None = None) -> ArchConfig:
    base = config_dir or _CONFIG_DIR
    path = base / f"arch_{arch_profile}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Arch config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ArchConfig(
        arch_profile=str(raw["arch_profile"]),
        history_id=str(raw["history_id"]),
        play_head=str(raw["play_head"]),
        history_dim=int(raw["history_dim"]),
        trunk_dim=int(raw["trunk_dim"]),
        num_res_blocks=int(raw["num_res_blocks"]),
        action_dim=int(raw["action_dim"]),
        hand_after_dim=int(raw["hand_after_dim"]),
        bid_hidden=int(raw["bid_hidden"]),
        belief_hidden=int(raw["belief_hidden"]),
        critic_hidden=tuple(int(x) for x in raw["critic_hidden"]),
        num_value_bins=int(raw.get("num_value_bins", 85)),
    )


def compute_rem_cards(
    cards: torch.Tensor,
    owner: torch.Tensor,
    rec_counts: torch.Tensor,
    dtype: torch.dtype,
    check: bool = True,
) -> torch.Tensor:
    """Compute remaining hand after playing candidate: cards[owner, 0] - legal_counts."""
    hand_after_int = cards[owner, 0, :].to(torch.int16) - rec_counts.to(torch.int16)
    if check and (hand_after_int < 0).any():
        raise AssertionError("Negative remaining card count in hand_after computation!")
    return hand_after_int.to(dtype) * 0.25


class Model(nn.Module):
    """SPEC v1.2 complete training model (Actor + Belief + Centralized Critic)."""

    def __init__(self, cfg: ArchConfig) -> None:
        super().__init__()
        self.cfg = cfg

        if cfg.uses_gru:
            self.history: nn.Module = GruFullHistory(hidden_dim=cfg.history_dim)
        else:
            self.history = Conv16History(hidden_dim=cfg.history_dim)

        trunk_in = ACTOR_STATIC_DIM + self.history.out_dim
        if cfg.arch_profile in ("unified_v1", "unified_v1_small"):
            from ddz.nn.unified import RoleTrunk, UnifiedPlayHead

            if cfg.history_id != f"gru{cfg.history_dim}_full" or cfg.play_head != "hand_after_unified_v1":
                raise ValueError("Unified profiles require matching GRU history and unified play head")
            self.trunk = RoleTrunk(trunk_in, cfg.trunk_dim, cfg.num_res_blocks)
            self.play_head = UnifiedPlayHead(cfg.trunk_dim, cfg.action_dim, cfg.hand_after_dim)
        else:
            self.trunk = StateTrunk(trunk_in, cfg.trunk_dim, cfg.num_res_blocks)
            self.play_head = PlayHead(
                trunk_dim=cfg.trunk_dim,
                action_dim=cfg.action_dim,
                use_hand_after=cfg.uses_hand_after,
                hand_after_dim=cfg.hand_after_dim,
            )
        self.bid_head = BidHead(trunk_dim=cfg.trunk_dim, hidden_dim=cfg.bid_hidden)
        self.belief_head = BeliefHead(trunk_dim=cfg.trunk_dim, hidden_dim=cfg.belief_hidden)
        self.critic_head = CentralizedCritic(
            trunk_dim=cfg.trunk_dim,
            hidden_dims=cfg.critic_hidden,
            num_bins=cfg.num_value_bins,
        )

    def _work_dtype(self) -> torch.dtype:
        return self.trunk.in_proj.weight.dtype

    def encode_with_hist_vec(self, obs: ActorBatch, hist_vec: torch.Tensor) -> torch.Tensor:
        """Encode static obs + precomputed history summary -> h[B, D]."""
        dtype = hist_vec.dtype
        c_feat = expand_cards(obs.cards, dtype=dtype)
        p_feat = expand_public(obs.public, dtype=dtype)
        return self.trunk(torch.cat([c_feat, p_feat, hist_vec], dim=-1))

    def encode(self, obs: ActorBatch) -> torch.Tensor:
        """Full encode from ActorBatch -> h[B, D]."""
        dtype = self._work_dtype()
        h_feat = expand_hist(obs.hist, obs.mask, dtype=dtype)
        hist_vec = self.history(h_feat, obs.mask)
        return self.encode_with_hist_vec(obs, hist_vec)

    def bid(self, h: torch.Tensor) -> torch.Tensor:
        return self.bid_head(h)

    def belief(self, h: torch.Tensor) -> torch.Tensor:
        return self.belief_head(h)

    def logits(
        self,
        h: torch.Tensor,
        obs: ActorBatch,
        legal: CSR,
        owner: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute unified FP32 logits [A] over mixed PLAY and CALL/ROB/DOUBLE CSR candidates.

        Branch-free and zero-GPU-sync so torch.compile fuses the full graph without graph breaks.
        """
        if owner is None:
            owner = segment_owner(legal.offsets, total_actions=legal.rec.shape[0])
        kinds = legal.rec[:, 15].long()
        is_play = kinds <= 14

        act_feat = expand_actions(legal.rec, dtype=h.dtype)
        rem_feat = None
        if self.play_head.use_hand_after:
            rem_feat = compute_rem_cards(
                obs.cards, owner, legal.rec[:, :15], dtype=h.dtype, check=False
            )
        play_scores = self.play_head(h, owner, act_feat, rem_feat)

        bid_k = (kinds - 15).clamp(0, 5)
        bid_all = self.bid_head(h)  # [B, 3, 2] fp32
        bid_scores = bid_all[owner, bid_k // 2, bid_k % 2]

        return torch.where(is_play, play_scores, bid_scores)

    def value(
        self,
        h: torch.Tensor,
        private: torch.Tensor,
        score_scale: float = 16.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.critic_head(h, private, score_scale=score_scale)

    def export_policy(self) -> PolicyOnly:
        """Export a Critic-free PolicyOnly copy for deployment & search."""
        return PolicyOnly.from_model(self)

    def count_parameters(self) -> dict[str, int]:
        def cnt(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters() if p.requires_grad)

        hist_p = cnt(self.history)
        trunk_p = cnt(self.trunk)
        play_p = cnt(self.play_head)
        bid_p = cnt(self.bid_head)
        bel_p = cnt(self.belief_head)
        cri_p = cnt(self.critic_head)
        deploy_p = hist_p + trunk_p + play_p + bid_p + bel_p
        return {
            "history": hist_p,
            "trunk": trunk_p,
            "play_head": play_p,
            "bid_head": bid_p,
            "belief_head": bel_p,
            "critic_head": cri_p,
            "deploy": deploy_p,
            "total": deploy_p + cri_p,
        }
