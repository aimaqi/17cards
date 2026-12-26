from __future__ import annotations

import numpy as np
import pytest
import torch

from ddz.env.env import Env
from ddz.env.types import Action, ActionKind, Deal, Phase
from ddz.nn.model import Model, load_arch_config
from ddz.obs.encoder import Encoder


@pytest.mark.parametrize("arch", ["large_v1", "unified_v1_small", "unified_v1"])
def test_actor_and_belief_invariant_to_unknown_card_reassignment(arch):
    """SPEC Section 2: Reassigning unknown cards across hidden containers must not change
    PolicyView, bid logits, play logits, or belief logits element-wise."""
    torch.manual_seed(0)
    enc = Encoder()
    model = Model(load_arch_config(arch))
    policy = model.export_policy()
    policy.eval()

    # Check PolicyOnly contains ZERO critic parameters
    param_names = [n for n, _ in policy.named_parameters()]
    assert not any("critic" in n for n in param_names)

    # Create two deals with IDENTICAL seat-0 hand and IDENTICAL bottom, but SWAPPED seat 1 & seat 2 hands
    env1 = Env()
    env1.reset(42, "classic_rob_v1")
    h0 = tuple(env1.hand_of(0).tolist())
    h1 = tuple(env1.hand_of(1).tolist())
    h2 = tuple(env1.hand_of(2).tolist())
    # Grab true bottom via training_state before reveal
    bot = tuple(env1.training_state(0).private[2].tolist())
    fc = int(np.argmax(env1.observe(0).public[4:7]))

    deal_a = Deal(hands=(h0, h1, h2), bottom=bot, first_caller=fc)
    # Swap seat 1 and seat 2 hands (same 17 cards each, same unknown pool from seat 0's POV)
    deal_b = Deal(hands=(h0, h2, h1), bottom=bot, first_caller=fc)

    e_a, e_b = Env(), Env()
    e_a.reset(100, "classic_rob_v1", deal=deal_a)
    e_b.reset(100, "classic_rob_v1", deal=deal_b)

    # 1. During CALL phase (unrevealed bottom + hidden hands)
    va = e_a.observe(0)
    vb = e_b.observe(0)
    assert np.array_equal(va.cards, vb.cards)
    assert np.array_equal(va.public, vb.public)
    assert np.array_equal(va.hist, vb.hist)
    assert np.array_equal(va.mask, vb.mask)

    with torch.inference_mode():
        la = e_a.legal(0) if e_a.pending() == (0,) else (Action.simple(ActionKind.NO_CALL), Action.simple(ActionKind.CALL))
        out_a, bel_a = policy(enc.actor([va]), enc.actions([la]))
        out_b, bel_b = policy(enc.actor([vb]), enc.actions([la]))
    assert torch.equal(out_a, out_b)
    assert torch.equal(bel_a, bel_b)

    # 2. Advance both identically into DOUBLE phase (seat 0 becomes landlord -> same 20 cards)
    for e in (e_a, e_b):
        while e.phase in (Phase.CALL, Phase.ROB):
            s = e.pending()[0]
            if e.phase == Phase.CALL:
                a = Action.simple(ActionKind.CALL if s == 0 else ActionKind.NO_CALL)
            else:
                a = Action.simple(ActionKind.NO_ROB)
            e.step({s: a})
    assert e_a.phase == Phase.DOUBLE and e_b.phase == Phase.DOUBLE

    # Sealed DOUBLE isolation: all 3 seats see UNKNOWN for everyone
    va_d = e_a.observe(0)
    vb_d = e_b.observe(0)
    assert np.array_equal(va_d.public[39:48], np.array([1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.uint8))
    assert np.array_equal(va_d.cards, vb_d.cards)
    assert np.array_equal(va_d.public, vb_d.public)

    # 3. Enter PLAY phase: seat 0 leads with same 20 cards, opponents have swapped 17 cards
    dbl = {0: Action.simple(ActionKind.DOUBLE), 1: Action.simple(ActionKind.NO_DOUBLE), 2: Action.simple(ActionKind.NO_DOUBLE)}
    e_a.step(dbl)
    e_b.step(dbl)
    assert e_a.phase == Phase.PLAY and e_b.phase == Phase.PLAY

    va_p = e_a.observe(0)
    vb_p = e_b.observe(0)
    leg_a = e_a.legal(0)
    leg_b = e_b.legal(0)
    assert leg_a == leg_b
    with torch.inference_mode():
        pa, ba = policy(enc.actor([va_p]), enc.actions([leg_a]))
        pb, bb = policy(enc.actor([vb_p]), enc.actions([leg_b]))
    assert torch.equal(pa, pb)
    assert torch.equal(ba, bb)
