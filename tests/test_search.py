from __future__ import annotations

import math
import numpy as np
import torch

from ddz import _ddz_search_cpp
from ddz.bots import HeuristicBot
from ddz.env.env import Env
from ddz.env.public_tracker import PublicTableTracker
from ddz.env.rules import parse_cards_text, score_to_bin
from ddz.env.types import Action, ActionKind, Deal, DoubleState, Phase
from ddz.nn.model import Model, load_arch_config
from ddz.search.candidates import select_root_candidates
from ddz.search.endgame import should_use_endgame, solve_endgame_batch
from ddz.search.rollout import run_rollout_batch
from ddz.search.sampler import enumerate_worlds, joint_nll, sample_worlds, summarize_belief


def _verify_world_constraints(view, worlds: np.ndarray) -> None:
    """Assert ZERO capacity violations, ZERO hard lower-bound violations, exact unknown sum."""
    W = worlds.shape[0]
    assert W > 0
    u = view.cards[6]
    n0 = int(view.public[23 + 1])
    n1 = int(view.public[23 + 2])
    bot_rev = bool(view.public[38] != 0)
    n2 = 0 if bot_rev else 3

    rel_landlord = -1
    if view.public[15 + 1] != 0:
        rel_landlord = 1
    elif view.public[15 + 2] != 0:
        rel_landlord = 2

    lb = np.zeros((3, 15), dtype=np.int32)
    if bot_rev and rel_landlord in (1, 2):
        hL = rel_landlord - 1
        bot = view.cards[4].astype(np.int32)
        played_L = view.cards[1 + rel_landlord].astype(np.int32)
        lb[hL] = np.maximum(0, bot - played_L)

    for w in range(W):
        ww = worlds[w].astype(np.int32)
        assert int(ww[0].sum()) == n0
        assert int(ww[1].sum()) == n1
        assert int(ww[2].sum()) == n2
        assert (ww >= lb).all()
        assert np.array_equal(ww.sum(axis=0), u.astype(np.int32))


def test_belief_dp_zero_constraint_violations_and_nan_fallback():
    rng = np.random.default_rng(42)
    env = Env()
    bots = [HeuristicBot(seed=i) for i in range(3)]

    checked = 0
    for ep in range(6):
        env.reset(3000 + ep, "classic_rob_v1")
        while True:
            pend = env.pending()
            if not pend:
                break
            s = pend[0]
            view = env.observe(s)
            priv = env.training_state(s).private
            beta = rng.normal(0.0, 1.2, size=(15, 3)).astype(np.float32)

            samp = sample_worlds(view, beta, num_worlds=16, tau_b=1.0, seed=100 + checked)
            assert samp.feasible and not samp.used_uniform_fallback
            _verify_world_constraints(view, samp.worlds)

            # Verify finite joint NLL on true hidden hands
            nll = joint_nll(view, priv, beta, tau_b=1.0)
            assert math.isfinite(nll) and nll >= -1e-9

            # Verify NaN in beta gracefully falls back to constrained uniform prior (SPEC 5.1)
            if checked % 10 == 0:
                bad_beta = beta.copy()
                bad_beta[0, 0] = float("nan")
                fb = sample_worlds(view, bad_beta, num_worlds=8, seed=999)
                assert fb.feasible and fb.used_uniform_fallback
                _verify_world_constraints(view, fb.worlds)

            checked += 1
            choices = {p: bots[p].act(env.observe(p), env.legal(p)) for p in pend}
            res = env.step(choices)
            if res.done or checked >= 45:
                break
        if checked >= 45:
            break
    assert checked >= 30


def test_belief_dp_exact_partition_function_normalization():
    """Enumerate ALL feasible worlds in a small endgame and check sum exp(-joint_nll) == 1.0."""
    # Construct a small endgame state via PublicTableTracker:
    # Seat 0 (landlord): holds 'A', '2' (2 cards); Seat 1: 2 cards; Seat 2: 2 cards -> 4 unknown cards total!
    # Start a fixed deal and play down or directly craft a minimal PolicyView!
    cards = np.zeros((7, 15), dtype=np.uint8)
    cards[0, 11] = 1  # A
    cards[0, 12] = 1  # 2
    # Unknown cards: two 5s, one K, one SJ (total 4 cards split 2 + 2 across rel1 & rel2)
    cards[6, 2] = 2
    cards[6, 10] = 1
    cards[6, 13] = 1
    # Revealed bottom had one K and landlord is rel 1 (played 0 Ks -> hard lower bound l[K, 0] = 1!)
    cards[4, 10] = 1

    pub = np.zeros(109, dtype=np.uint8)
    pub[3] = 1          # PHASE_PLAY
    pub[15 + 1] = 1     # rel_landlord = 1
    pub[19 + 3] = 1     # table empty
    pub[23:26] = [2, 2, 2]
    pub[29] = 1
    pub[38] = 1         # bottom_revealed = True
    pub[39 + 1] = 1
    pub[42 + 1] = 1
    pub[45 + 1] = 1
    pub[108] = 1        # classic_rob_v1

    from ddz.env.types import PolicyView
    view = PolicyView(
        seat=0, rule_id="classic_rob_v1", phase=Phase.PLAY,
        cards=cards, public=pub,
        hist=np.zeros((1, 20), dtype=np.uint8),
        mask=np.zeros((1,), dtype=np.bool_),
        hist_len=0,
    )
    beta = np.random.default_rng(7).normal(0.0, 1.5, size=(15, 3)).astype(np.float32)

    enum = enumerate_worlds(view, beta, max_worlds=64, tau_b=1.0)
    assert enum.feasible and enum.complete
    # After fixing K -> rel1 (1 card left for rel1, 2 left for rel2 from {5, 5, SJ}):
    # rel1 can get either {5} (leaving {5, SJ} for rel2) OR {SJ} (leaving {5, 5} for rel2) -> exactly 2 worlds!
    assert enum.worlds.shape[0] == 2
    _verify_world_constraints(view, enum.worlds)
    assert abs(float(enum.probs.sum()) - 1.0) < 1e-12

    # Check exact joint_nll matches -log(prob) for EVERY enumerated world!
    prob_sum_from_nll = 0.0
    for w in range(enum.worlds.shape[0]):
        nll = joint_nll(view, enum.worlds[w], beta, tau_b=1.0)
        p_from_nll = math.exp(-nll)
        assert abs(p_from_nll - float(enum.probs[w])) < 1e-10
        prob_sum_from_nll += p_from_nll
    assert abs(prob_sum_from_nll - 1.0) < 1e-10


def test_mandatory_candidate_recall():
    env = Env()
    # Give seat 0 a bomb (7777), rocket (SJ BJ), and a 1-shot finish? No, 17 cards -> test bomb/rocket/PASS recall
    env.reset(42, "dz_fixed_v1")
    # Play 1 single so next player is following (has PASS)
    s0 = env.pending()[0]
    leg0 = env.legal(s0)
    env.step({s0: next(a for a in leg0 if a.kind == ActionKind.SINGLE)})

    s1 = env.pending()[0]
    leg1 = env.legal(s1)
    # Artificially bury PASS and any BOMB/ROCKET with logit = -100
    logits = np.linspace(1.0, 10.0, len(leg1), dtype=np.float32)
    for i, a in enumerate(leg1):
        if a.kind in (ActionKind.PASS, ActionKind.BOMB, ActionKind.ROCKET):
            logits[i] = -100.0

    sel = select_root_candidates(leg1, logits, my_hand_size=env.hand_size(s1), width=4)
    # Slot 0 MUST be top-1 prior
    assert sel.legal_indices[0] == int(np.argmax(logits))
    # PASS MUST be recalled despite -100 logit!
    assert any(a.kind == ActionKind.PASS for a in sel.actions)
    if any(a.kind == ActionKind.BOMB for a in leg1):
        assert any(a.kind == ActionKind.BOMB for a in sel.actions)
    if any(a.kind == ActionKind.ROCKET for a in leg1):
        assert any(a.kind == ActionKind.ROCKET for a in sel.actions)


def test_alphabeta_exact_endgame_bomb_finish_and_asymmetric_double():
    """Exact endgame verification:
    Landlord (seat 0) holds [3, 4, 4, 4, 4] (5 cards, 1 single 3 + bomb 4444).
    Peasant f (seat 1, doubled x2) holds [BJ] (1 card, unbeatable single!).
    Peasant g (seat 2, no double x1) holds [2] (1 card).
    If Landlord leads single '3', Peasant f plays BJ and wins IMMEDIATELY (Landlord loses -3)!
    If Landlord leads BOMB '4444' first (doubles multiplier!), both peasants must PASS, then Landlord plays '3' and WINS (+6)!
    Alpha-Beta MUST prove BOMB '4444' yields +6 and single '3' yields -3 (exact raw score)!
    """
    cards = np.zeros((7, 15), dtype=np.uint8)
    cards[0] = parse_cards_text("3 4 4 4 4")
    # Remaining unknown: BJ (in seat 1) + 2 (in seat 2)
    cards[6] = parse_cards_text("2 BJ")
    # Mark all other cards as played so unknown plane is consistent
    deck = np.array([4]*13 + [1, 1], dtype=np.uint8)
    cards[1] = deck - cards[0] - cards[6]

    pub = np.zeros(109, dtype=np.uint8)
    pub[3] = 1          # PHASE_PLAY
    pub[15 + 0] = 1     # landlord = seat 0 (me)
    pub[19 + 3] = 1     # empty table (my lead)
    pub[23:26] = [5, 1, 1]  # total 7 cards <= 14 -> endgame!
    pub[26:29] = [2, 2, 2]  # all seats already played -> no spring
    pub[29] = 1
    pub[38] = 1         # bottom revealed
    # Doubles: seat 0 = NO (1), seat 1 = YES (2), seat 2 = NO (1) -> dL*(df+dg) = 1*(2+1) = 3!
    pub[39 + 0 * 3 + int(DoubleState.NO)] = 1
    pub[39 + 1 * 3 + int(DoubleState.YES)] = 1
    pub[39 + 2 * 3 + int(DoubleState.NO)] = 1
    pub[108] = 1        # classic_rob_v1

    from ddz.env.types import PolicyView
    view = PolicyView(
        seat=0, rule_id="classic_rob_v1", phase=Phase.PLAY,
        cards=cards, public=pub,
        hist=np.zeros((1, 20), dtype=np.uint8),
        mask=np.zeros((1,), dtype=np.bool_),
        hist_len=0,
    )
    assert should_use_endgame(view)

    from ddz import _ddz_cpp
    raw_leg = _ddz_cpp.generate_legal_play_moves(cards[0], bytes(19), True, "classic_rob_v1")
    leg = [Action.from_bytes(raw_leg[i].tobytes()) for i in range(raw_leg.shape[0])]

    world = np.zeros((1, 3, 15), dtype=np.uint8)
    world[0, 0] = parse_cards_text("BJ")  # rel1 (seat 1)
    world[0, 1] = parse_cards_text("2")   # rel2 (seat 2)

    deadline = _ddz_search_cpp.steady_clock_ns() + 5_000_000_000
    ok, scores, nodes = solve_endgame_batch(view, raw_leg, world, deadline, num_threads=2)
    assert ok and nodes > 0

    bomb_idx = next(i for i, a in enumerate(leg) if a.kind == ActionKind.BOMB)
    single3_idx = next(i for i, a in enumerate(leg) if a.kind == ActionKind.SINGLE and a.main == 0)

    # Bomb 4444 -> multiplier 2 * 1 * (2 + 1) = +6!
    assert int(scores[0, bomb_idx]) == 6
    # Single 3 -> Peasant 1 plays BJ and wins -> -1 * 1 * (2 + 1) = -3!
    assert int(scores[0, single3_idx]) == -3


def test_batched_rollout_deterministic_and_valid_scores():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(load_arch_config("small_v1"))
    pol = model.export_policy().to(device).eval()

    env = Env()
    env.reset(8080, "classic_rob_v1")
    bots = [HeuristicBot(seed=i) for i in range(3)]
    # Advance to PLAY phase
    while env.phase != Phase.PLAY:
        pend = env.pending()
        env.step({s: bots[s].act(env.observe(s), env.legal(s)) for s in pend})

    s = env.pending()[0]
    view = env.observe(s, full_history=False)
    leg = env.legal(s)
    beta = np.zeros((15, 3), dtype=np.float32)
    samp = sample_worlds(view, beta, num_worlds=4, seed=11)
    assert samp.feasible

    sel = select_root_candidates(leg, np.zeros(len(leg), dtype=np.float32), env.hand_size(s), width=4)
    dl = _ddz_search_cpp.steady_clock_ns() + 10_000_000_000
    ok1, sc1 = run_rollout_batch(view, sel.matrix, samp.worlds, pol, device, base_seed=555, deadline_ns=dl)
    ok2, sc2 = run_rollout_batch(view, sel.matrix, samp.worlds, pol, device, base_seed=555, deadline_ns=dl)
    assert ok1 and ok2
    assert np.array_equal(sc1, sc2)
    for v in sc1.reshape(-1).tolist():
        assert v != 0
        score_to_bin(v)


def test_public_table_tracker_byte_identical_to_cpp_env():
    """Verify PublicTableTracker (online advisor engine) produces BYTE-IDENTICAL PolicyView
    to C++ Env.observe(0) across auction, redeals, revealed bottom, doubles, and full play."""
    env = Env()
    bots = [HeuristicBot(seed=i + 100) for i in range(3)]

    for ep in range(15):
        env.reset(7000 + ep, "classic_rob_v1")
        tracker = PublicTableTracker("classic_rob_v1")
        fc = int(np.argmax(env.observe(0).public[4:7]))
        tracker.start_classic_deal(env.hand_of(0), first_caller=fc)

        while True:
            pend = env.pending()
            if not pend:
                break

            # Assert BYTE-FOR-BYTE parity of Seat 0's PolicyView!
            v_env = env.observe(0, full_history=True)
            v_trk = tracker.build_policy_view(full_history=True)
            assert np.array_equal(v_env.cards, v_trk.cards), f"cards mismatch ep={ep} phase={env.phase}"
            assert np.array_equal(v_env.public, v_trk.public), f"public mismatch ep={ep} phase={env.phase}"
            assert np.array_equal(v_env.hist, v_trk.hist), f"hist mismatch ep={ep} phase={env.phase}"
            assert np.array_equal(v_env.mask, v_trk.mask), f"mask mismatch ep={ep} phase={env.phase}"
            assert v_env.phase == v_trk.phase

            if env.phase == Phase.PLAY and pend == (0,):
                assert env.legal(0) == tracker.legal_for_me()

            # Test undo round-trip occasionally
            if ep == 0 and env.phase == Phase.PLAY and pend == (0,):
                leg0 = tracker.legal_for_me()
                tracker.apply_play(0, leg0[0])
                assert tracker.undo()
                v_after_undo = tracker.build_policy_view(full_history=True)
                assert np.array_equal(v_env.cards, v_after_undo.cards)
                assert np.array_equal(v_env.public, v_after_undo.public)
                assert np.array_equal(v_env.hist, v_after_undo.hist)

            choices = {s: bots[s].act(env.observe(s), env.legal(s)) for s in pend}
            prev_phase = env.phase
            res = env.step(choices)

            if prev_phase in (Phase.CALL, Phase.ROB):
                s = pend[0]
                is_yes = choices[s].kind in (ActionKind.CALL, ActionKind.ROB)
                status = tracker.apply_auction(s, is_yes)
                if res.redealt:
                    assert status == "redeal"
                    fc = int(np.argmax(env.observe(0).public[4:7]))
                    tracker.start_classic_deal(env.hand_of(0), first_caller=fc)
                elif env.phase == Phase.DOUBLE:
                    assert status == "need_bottom"
                    tracker.reveal_bottom(env.public_bottom)
            elif prev_phase == Phase.DOUBLE:
                dbls = tuple(choices[s].kind == ActionKind.DOUBLE for s in range(3))
                tracker.apply_doubles(dbls)
            elif prev_phase == Phase.PLAY:
                s = pend[0]
                if s != 0:
                    # Verify opponent play matcher resolves exact action
                    c_arr = np.asarray(choices[s].counts, dtype=np.uint8)
                    matches = tracker.match_opponent_play(s, c_arr)
                    assert choices[s] in matches
                tracker.apply_play(s, choices[s])

            if res.done:
                assert tracker.phase == Phase.DONE
                break
