from __future__ import annotations

import torch

from ddz.env.env import Env
from ddz.nn.model import Model, load_arch_config
from ddz.obs.csr import (
    dense_log_softmax_and_entropy,
    segment_entropy,
    segment_log_softmax,
    segment_sample,
)
from ddz.obs.encoder import Encoder


def test_csr_log_softmax_and_entropy_match_dense_fp64():
    torch.manual_seed(123)
    lengths = [1, 2, 7, 35, 180]
    offsets = torch.tensor([0] + [sum(lengths[: i + 1]) for i in range(len(lengths))], dtype=torch.int32)
    A = int(offsets[-1])

    logits_csr = torch.randn(A, dtype=torch.float32, requires_grad=True)
    logits_ref = logits_csr.detach().double().requires_grad_(True)

    lp_csr = segment_log_softmax(logits_csr, offsets)
    ent_csr = segment_entropy(lp_csr, offsets)

    lp_ref, ent_ref = dense_log_softmax_and_entropy(logits_ref, offsets, dtype=torch.float64)

    assert torch.allclose(lp_csr.double(), lp_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ent_csr.double(), ent_ref, atol=1e-5, rtol=1e-5)
    # Single-action row (K=1) must have strictly 0 log_prob and 0 entropy
    assert abs(lp_csr[0].item()) < 1e-6
    assert abs(ent_csr[0].item()) < 1e-6

    # Verify gradient parity (policy + entropy loss)
    w = torch.randn(A, dtype=torch.float64)
    loss_csr = (lp_csr * w.float()).sum() - 0.01 * ent_csr.sum()
    loss_ref = (lp_ref * w).sum() - 0.01 * ent_ref.sum()
    loss_csr.backward()
    loss_ref.backward()
    assert torch.allclose(logits_csr.grad.double(), logits_ref.grad, atol=1e-4, rtol=1e-4)

    # Verify segment_sample returns valid in-range indices and exact logp
    gen = torch.Generator().manual_seed(7)
    picks, picked_lp = segment_sample(logits_csr.detach(), offsets, temperature=1.0, generator=gen)
    assert picks.shape == (len(lengths),)
    for i, k in enumerate(lengths):
        p = int(picks[i].item())
        assert 0 <= p < k
        assert abs(picked_lp[i].item() - lp_csr[int(offsets[i]) + p].item()) < 1e-6


def test_action_permutation_equivariance():
    """SPEC Section 2: Reordering candidate list must permute logits identically."""
    torch.manual_seed(99)
    env = Env()
    env.reset(2026, "dz_fixed_v1")
    s = env.pending()[0]
    view = env.observe(s)
    leg = list(env.legal(s))
    assert len(leg) > 10

    perm = torch.randperm(len(leg)).tolist()
    leg_perm = [leg[i] for i in perm]

    enc = Encoder()
    model = Model(load_arch_config("large_v1")).eval()
    obs = enc.actor([view])

    with torch.inference_mode():
        h = model.encode(obs)
        logits_orig = model.logits(h, obs, enc.actions([leg]))
        logits_perm = model.logits(h, obs, enc.actions([leg_perm]))

    assert torch.allclose(logits_orig[perm], logits_perm, atol=1e-5)
