from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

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
        if not has_any.any():
            return torch.zeros((B, self.out_dim), device=hist_feat.device, dtype=hist_feat.dtype)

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

    def forward(self, hist_feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Replay full padded prefix: hist_feat [B, H, 57], mask bool [B, H] -> [B, 2*C]."""
        B, H, _ = hist_feat.shape
        lengths = mask.long().sum(dim=1)  # [B]
        valid_rows = lengths > 0
        out = torch.zeros((B, self.out_dim), device=hist_feat.device, dtype=hist_feat.dtype)
        if not valid_rows.any():
            return out

        sel_feat = hist_feat[valid_rows]
        sel_mask = mask[valid_rows]
        sel_len = lengths[valid_rows]
        x = F.silu(self.event_proj(sel_feat)) * sel_mask.to(sel_feat.dtype).unsqueeze(-1)

        packed = pack_padded_sequence(
            x, sel_len.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, h_n = self.gru(packed)
        seq_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=H)

        last_h = h_n.squeeze(0)  # [B_valid, C], exact hidden at sel_len - 1
        mean_h = (seq_out * sel_mask.to(seq_out.dtype).unsqueeze(-1)).sum(dim=1) / (
            sel_len.to(seq_out.dtype).unsqueeze(-1)
        )
        out[valid_rows] = torch.cat([last_h, mean_h], dim=-1)
        return out
