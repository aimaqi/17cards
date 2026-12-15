from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ddz.obs.schema import HIST_EVENT_FLOAT_DIM


class Conv16History(nn.Module):
    """Causal 2-layer dilated Conv1d history encoder over recent 16 public events."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = hidden_dim * 2
        self.event_proj = nn.Linear(HIST_EVENT_FLOAT_DIM, hidden_dim, bias=True)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=1, bias=True)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2, bias=True)

    def forward(self, hist_feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """hist_feat: [B, H, 57], mask: bool [B, H] -> [B, 2*hidden_dim]."""
        B, H, _ = hist_feat.shape
        m_f = mask.to(hist_feat.dtype)  # [B, H]
        x = F.silu(self.event_proj(hist_feat)) * m_f.unsqueeze(-1)  # [B, H, C]
        x = x.transpose(1, 2)  # [B, C, H]

        # Causal left-only padding: dilation=1 -> pad_left=2; dilation=2 -> pad_left=4
        x = F.pad(x, (2, 0))
        x = F.silu(self.conv1(x)) * m_f.unsqueeze(1)
        x = F.pad(x, (4, 0))
        x = F.silu(self.conv2(x)) * m_f.unsqueeze(1)

        lengths = mask.long().sum(dim=1)  # [B]
        has_any = lengths > 0
        last_idx = (lengths - 1).clamp_min(0)
        batch_idx = torch.arange(B, device=hist_feat.device)
        last_h = x[batch_idx, :, last_idx]  # [B, C]
        mean_h = x.sum(dim=2) / lengths.clamp_min(1).to(hist_feat.dtype).unsqueeze(-1)
        out = torch.cat([last_h, mean_h], dim=-1)
        return out * has_any.to(hist_feat.dtype).unsqueeze(-1)


@dataclass
class IncrementalGruState:
    """Per-observer cached GRU hidden state for O(1) online step inference."""

    h: torch.Tensor      # [B, C]
    h_sum: torch.Tensor  # [B, C]
    count: torch.Tensor  # int64 [B]

    def clone(self) -> IncrementalGruState:
        return IncrementalGruState(
            h=self.h.clone(),
            h_sum=self.h_sum.clone(),
            count=self.count.clone(),
        )


class GruFullHistory(nn.Module):
    """Full-deal prefix GRU history encoder with exact incremental online stepping."""

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = hidden_dim * 2
        self.event_proj = nn.Linear(HIST_EVENT_FLOAT_DIM, hidden_dim, bias=True)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bias=True)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> IncrementalGruState:
        return IncrementalGruState(
            h=torch.zeros((batch_size, self.hidden_dim), device=device, dtype=dtype),
            h_sum=torch.zeros((batch_size, self.hidden_dim), device=device, dtype=dtype),
            count=torch.zeros((batch_size,), device=device, dtype=torch.int64),
        )

    def summarize(self, state: IncrementalGruState) -> torch.Tensor:
        """Convert IncrementalGruState into [B, 2*C] feature vector (all zeros when count==0)."""
        has_any = state.count > 0
        denom = state.count.clamp_min(1).to(state.h.dtype).unsqueeze(-1)
        mean_h = state.h_sum / denom
        out = torch.cat([state.h, mean_h], dim=-1)
        return out * has_any.to(state.h.dtype).unsqueeze(-1)

    def step(
        self,
        state: IncrementalGruState,
        event_feat: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> Tuple[IncrementalGruState, torch.Tensor]:
        """Advance cached GRU state by 1 newly observed event: event_feat [B, 57]."""
        x = F.silu(self.event_proj(event_feat)).unsqueeze(1)  # [B, 1, C]
        out, h_next = self.gru(x, state.h.unsqueeze(0))
        y = out.squeeze(1)       # [B, C]
        h_new = h_next.squeeze(0)  # [B, C]

        if valid_mask is None:
            new_state = IncrementalGruState(
                h=h_new,
                h_sum=state.h_sum + y,
                count=state.count + 1,
            )
        else:
            vm = valid_mask.unsqueeze(-1)
            new_state = IncrementalGruState(
                h=torch.where(vm, h_new, state.h),
                h_sum=torch.where(vm, state.h_sum + y, state.h_sum),
                count=state.count + valid_mask.to(torch.int64),
            )
        return new_state, self.summarize(new_state)

    def advance(
        self, state: IncrementalGruState, hist_feat: torch.Tensor, mask: torch.Tensor,
    ) -> IncrementalGruState:
        """Consume a left-aligned variable-length suffix per observer in one GRU call."""
        if hist_feat.shape[1] == 0:
            return state
        valid = mask.to(hist_feat.dtype).unsqueeze(-1)
        x = F.silu(self.event_proj(hist_feat)) * valid
        seq, _ = self.gru(x, state.h.unsqueeze(0).contiguous())
        lengths = mask.sum(dim=1)
        rows = torch.arange(len(lengths), device=lengths.device)
        last = seq[rows, (lengths - 1).clamp_min(0)]
        return IncrementalGruState(
            torch.where(lengths[:, None] > 0, last, state.h),
            state.h_sum + (seq * valid).sum(1),
            state.count + lengths,
        )

    def forward(self, hist_feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Replay full padded prefix: hist_feat [B, H, 57], mask bool [B, H] -> [B, 2*C].

        Runs dense causal cuDNN GRU directly over [B, H, C] without pack_padded_sequence or
        CPU-GPU sync: since unidirectional GRU is strictly causal, seq_out[i, L_i - 1] and the
        masked prefix mean match pack_padded_sequence identically in both forward and backward.
        """
        B, H, _ = hist_feat.shape
        if H == 0:
            return torch.zeros((B, self.out_dim), device=hist_feat.device, dtype=hist_feat.dtype)

        # On CUDA eager mode, bucket H to multiples of 32 so cuDNN GRU workspace stays reused
        # across plies/minibatches instead of fragmenting VRAM across dozens of distinct H values.
        if hist_feat.is_cuda and not torch.compiler.is_compiling():
            pad = (-H) & 31
            if pad:
                hist_feat = F.pad(hist_feat, (0, 0, 0, pad))
                mask = F.pad(mask, (0, pad))

        mask_f = mask.to(hist_feat.dtype)
        x = F.silu(self.event_proj(hist_feat)) * mask_f.unsqueeze(-1)
        seq_out, _ = self.gru(x)  # [B, H, C]

        lengths = mask.long().sum(dim=1)  # [B]
        has_any = (lengths > 0).to(seq_out.dtype).unsqueeze(-1)
        last_idx = (lengths - 1).clamp_min(0)
        batch_idx = torch.arange(B, device=seq_out.device)
        last_h = seq_out[batch_idx, last_idx]  # [B, C]
        mean_h = (seq_out * mask_f.unsqueeze(-1)).sum(dim=1) / (
            lengths.clamp_min(1).to(seq_out.dtype).unsqueeze(-1)
        )
        return torch.cat([last_h, mean_h], dim=-1) * has_any
