from __future__ import annotations

import math
from typing import Tuple

import torch


def segment_owner(
    offsets: torch.Tensor,
    check: bool = False,
    total_actions: int | None = None,
) -> torch.Tensor:
    """Return int64[A] mapping each CSR action index to its owning state index 0..B-1.

    Passing `total_actions=A` avoids PyTorch's internal repeats.sum().item() CUDA sync!
    """
    lengths = (offsets[1:] - offsets[:-1]).to(torch.int64)
    if check and (lengths <= 0).any():
        raise ValueError("Every state row in CSR must have at least 1 legal action")
    B = lengths.shape[0]
    return torch.repeat_interleave(
        torch.arange(B, device=offsets.device, dtype=torch.int64),
        lengths,
        output_size=total_actions,
    )


def segment_log_softmax(
    logits: torch.Tensor,
    offsets: torch.Tensor,
    owner: torch.Tensor | None = None,
) -> torch.Tensor:
    """Numerically stable FP32 per-segment log-softmax over CSR logits[A]."""
    x = logits.float()
    B = offsets.shape[0] - 1
    if owner is None:
        owner = segment_owner(offsets, total_actions=x.shape[0])

    # Segment max via scatter_reduce(amax) — detach since constant shift is invariant
    with torch.no_grad():
        seg_max = torch.full((B,), float("-inf"), device=x.device, dtype=torch.float32)
        seg_max.scatter_reduce_(0, owner, x, reduce="amax", include_self=True)

    shifted = x - seg_max[owner]
    exp_x = torch.exp(shifted)
    seg_sum = torch.zeros((B,), device=x.device, dtype=torch.float32)
    seg_sum.scatter_add_(0, owner, exp_x)

    log_denom = seg_max + torch.log(seg_sum)
    return x - log_denom[owner]


def segment_entropy(
    log_probs: torch.Tensor,
    offsets: torch.Tensor,
    owner: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalized per-row entropy E_t = -sum(p log p) / log(max(2, K_t)) in FP32 [B]."""
    lp = log_probs.float()
    p = torch.exp(lp)
    B = offsets.shape[0] - 1
    if owner is None:
        owner = segment_owner(offsets, total_actions=lp.shape[0])

    # Avoid 0 * (-inf) = NaN for padded/extreme -inf probabilities
    neg_p_lp = torch.where(p > 0.0, -p * lp, torch.zeros_like(lp))
    ent = torch.zeros((B,), device=lp.device, dtype=torch.float32)
    ent.scatter_add_(0, owner, neg_p_lp)

    lengths = (offsets[1:] - offsets[:-1]).float().clamp_min(2.0)
    return ent / torch.log(lengths)


def segment_sample(
    logits: torch.Tensor,
    offsets: torch.Tensor,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
    owner: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample one local action index per segment via Gumbel-max; return (local_pick[B], logp[B])."""
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    B = offsets.shape[0] - 1
    A = logits.shape[0]
    if owner is None:
        owner = segment_owner(offsets, total_actions=A)
    scaled = logits.float() / float(temperature)
    log_probs = segment_log_softmax(scaled, offsets, owner=owner)

    # Gumbel-max trick: argmax_a (log_prob_a + gumbel_a) == exact multinomial sample!
    u = torch.empty(A, device=logits.device, dtype=torch.float32).uniform_(
        1e-7, 1.0 - 1e-7, generator=generator
    )
    gumbel = -torch.log(-torch.log(u))
    perturbed = log_probs + gumbel

    # Find segment argmax cleanly
    seg_max = torch.full((B,), float("-inf"), device=logits.device, dtype=torch.float32)
    seg_max.scatter_reduce_(0, owner, perturbed, reduce="amax", include_self=True)

    # Tie-break deterministically by lowest index within segment
    is_max = perturbed == seg_max[owner]
    idx = torch.arange(A, device=logits.device, dtype=torch.int64)
    cand_idx = torch.where(is_max, idx, torch.full_like(idx, A))
    global_pick = torch.full((B,), A, device=logits.device, dtype=torch.int64)
    global_pick.scatter_reduce_(0, owner, cand_idx, reduce="amin", include_self=True)

    local_pick = (global_pick - offsets[:-1].to(torch.int64)).to(torch.int32)
    # Behavior log_prob is evaluated at temperature=1 per SPEC Section 1.3
    true_log_probs = (
        log_probs if temperature == 1.0 else segment_log_softmax(logits.float(), offsets, owner=owner)
    )
    picked_logp = true_log_probs[global_pick]
    return local_pick, picked_logp


def dense_log_softmax_and_entropy(
    logits: torch.Tensor,
    offsets: torch.Tensor,
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dense reference implementation for CSR parity unit tests (SPEC Section 2 & 4.2)."""
    B = offsets.shape[0] - 1
    lengths = (offsets[1:] - offsets[:-1]).tolist()
    kmax = max(lengths)
    if min(lengths) <= 0:
        raise ValueError("Every row must have at least one legal action")

    dense = torch.full((B, kmax), float("-inf"), device=logits.device, dtype=dtype)
    mask = torch.zeros((B, kmax), device=logits.device, dtype=torch.bool)
    x = logits.to(dtype)
    for i in range(B):
        s, e = int(offsets[i]), int(offsets[i + 1])
        k = e - s
        dense[i, :k] = x[s:e]
        mask[i, :k] = True

    lp_dense = torch.log_softmax(dense, dim=-1)
    # Mask lp_dense BEFORE multiplying to prevent 0 * (-inf) = NaN in backward
    safe_lp = torch.where(mask, lp_dense, torch.zeros_like(lp_dense))
    p_dense = torch.where(mask, torch.exp(safe_lp), torch.zeros_like(safe_lp))
    neg_p_lp = -p_dense * safe_lp
    ent = neg_p_lp.sum(dim=-1) / torch.tensor(
        [math.log(max(2, k)) for k in lengths], device=logits.device, dtype=dtype
    )

    # Flatten back to CSR [A]
    flat_parts = [lp_dense[i, : lengths[i]] for i in range(B)]
    return torch.cat(flat_parts, dim=0), ent
