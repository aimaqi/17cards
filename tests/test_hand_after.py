from __future__ import annotations

from dataclasses import replace
import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.env.rules import parse_cards_text
from ddz.env.types import Action, ActionKind, ActorBatch
from ddz.nn.model import Model, compute_rem_cards, load_arch_config
from ddz.obs.encoder import Encoder


def test_hand_after_33345678K_regression_and_initial_dot64_parity():
    """SPEC Section 3.3 regression: in hand 33345678K, 333K leaves 45678, 3334 leaves 5678K,
    and zero-initialized hand_after produces exact identical logits to dot64."""
    hand = parse_cards_text("3 3 3 4 5 6 7 8 K")
    raw = _ddz_cpp.generate_legal_play_moves(hand, bytes(19), True, "classic_rob_v1")
    acts = [Action.from_bytes(raw[i].tobytes()) for i in range(raw.shape[0])]

    c_333K = tuple(parse_cards_text("3 3 3 K").tolist())
    c_3334 = tuple(parse_cards_text("3 3 3 4").tolist())
    a_333K = next(a for a in acts if a.kind == ActionKind.TRIPLE_SINGLE and a.counts == c_333K)
    a_3334 = next(a for a in acts if a.kind == ActionKind.TRIPLE_SINGLE and a.counts == c_3334)

    cards = torch.zeros((1, 7, 15), dtype=torch.uint8)
    cards[0, 0] = torch.from_numpy(hand)
    enc = Encoder()
    csr = enc.actions([[a_333K, a_3334]])
    owner = torch.zeros(2, dtype=torch.int64)
    rem = compute_rem_cards(cards, owner, csr.rec[:, :15], dtype=torch.float32)

    expected_333K = torch.from_numpy(parse_cards_text("4 5 6 7 8")).float() * 0.25
    expected_3334 = torch.from_numpy(parse_cards_text("5 6 7 8 K")).float() * 0.25
    assert torch.allclose(rem[0], expected_333K)
    assert torch.allclose(rem[1], expected_3334)

    # Zero-initialized hand_after64 must match dot64 logits identically at init
    cfg_ha = load_arch_config("large_v1")
    cfg_dot = replace(cfg_ha, play_head="dot64")
    torch.manual_seed(7)
    m_ha = Model(cfg_ha).eval()
    m_dot = Model(cfg_dot).eval()
    # Copy all shared weights
    m_dot.load_state_dict(
        {k: v for k, v in m_ha.state_dict().items() if not k.startswith("play_head.ha_")},
        strict=True,
    )

    obs = ActorBatch(
        cards=cards,
        public=torch.zeros((1, 109), dtype=torch.uint8),
        hist=torch.zeros((1, 1, 20), dtype=torch.uint8),
        mask=torch.zeros((1, 1), dtype=torch.bool),
    )
    with torch.inference_mode():
        l_ha = m_ha.logits(m_ha.encode(obs), obs, csr)
        l_dot = m_dot.logits(m_dot.encode(obs), obs, csr)
    assert torch.allclose(l_ha, l_dot, atol=1e-6)
