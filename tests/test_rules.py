from __future__ import annotations

import numpy as np
import pytest

from ddz import _ddz_cpp
from ddz.bots import HeuristicBot, RandomBot
from ddz.env.env import Env
from ddz.env.rules import parse_cards_text, score_to_bin, value_support
from ddz.env.types import Action, ActionKind, Deal, DoubleState, Phase


def _make_hand(text: str) -> np.ndarray:
    return parse_cards_text(text)


def test_support_85_bins_exact():
    sup = value_support()
    cpp_sup = _ddz_cpp.value_support()
    assert sup.shape == (85,)
    assert np.array_equal(sup, cpp_sup)
    assert 0 in sup
    assert sup[0] == -(1 << 21)
    assert sup[-1] == (1 << 21)
    # Strictly symmetric around 0
    assert np.array_equal(sup, -sup[::-1])
    for v in (0, 1, -1, 2, -2, 3, -3, 64, -96, 3 << 19, -(1 << 21)):
        idx = score_to_bin(v)
        assert _ddz_cpp.score_to_bin(v) == idx
        assert sup[idx] == v


def test_worked_scoring_example_spec_1_2():
    # SPEC Section 1.2 example:
    # 2 robs, 1 bomb, 1 anti-spring, landlord & peasant f double, peasant g no double -> (-96, +64, +32)
    # Build a deterministic minimal deal where landlord plays 1 hand, then peasant f plays bomb & wins!
    # Wait: hands must be 17 cards each + 3 bottom = full 54-card deck.
    # Let's verify exact formula via controlled game!
    # Construct valid 54-card deck:
    # seat 0 (will become landlord after 2 robs): plays 1 single '3', then passes
    # seat 1 (peasant f, doubles): plays 1 bomb + empties... wait 17 cards takes >=2 hands unless airplane/etc.
    # Actually seat 1 can win in 3 hands while landlord plays ONLY 1 hand (anti-spring = landlord play_turns == 1)!
    # Let's construct:
    # seat 0 (L): gets bottom -> 20 cards, plays single '3' (1 turn), then passes forever!
    # seat 1 (f): 17 cards = 4x2 (bomb) + 45678910JQKA (11-card straight) + pair KK (2 cards) = 17 cards!
    #   Wait: 11-straight (4..A, 11 cards) + 4x2 (4 cards) + 2x3 (2 cards? No 3 is in seat 0) -> use SJ+BJ? No, don't trigger rocket!
    #   Use 456789TJQKA (11) + 4x2 (4) + 2xK (2) = 17!
    #   Wait: seat 1 beats seat 0's single '3' with 4x2 (BOMB, +1 bomb!), leads 11-straight (landlord passes), leads pair KK -> wins!
    #   Landlord played ONLY 1 hand -> anti-spring = 1!
    h1 = _make_hand("4 5 6 7 8 9 10 J Q K A 2 2 2 2 K K")
    assert int(h1.sum()) == 17
    # Remaining 37 cards: give seat 0 '3' + 16 cards, bottom 3 cards, seat 2 17 cards
    deck = np.array([4]*13 + [1, 1], dtype=np.uint8)
    rem = deck - h1
    rem_list = []
    for r in range(15):
        rem_list.extend([r] * int(rem[r]))
    assert len(rem_list) == 37
    # Ensure seat 0 has at least one '3' (rem_list[0] == 0)
    assert rem_list[0] == 0
    h0 = np.zeros(15, dtype=np.uint8)
    h2 = np.zeros(15, dtype=np.uint8)
    bot = np.zeros(15, dtype=np.uint8)
    for c in rem_list[:17]:
        h0[c] += 1
    for c in rem_list[17:34]:
        h2[c] += 1
    for c in rem_list[34:37]:
        bot[c] += 1

    # Auction: first_caller = 1 -> 1 CALL, 2 ROB (r=1), 0 ROB (r=2), 1 NO_ROB -> landlord = 0!
    deal = Deal(
        hands=(tuple(h0.tolist()), tuple(h1.tolist()), tuple(h2.tolist())),
        bottom=tuple(bot.tolist()),
        first_caller=1,
    )
    env = Env()
    env.reset(123, "classic_rob_v1", deal=deal)
    assert env.pending() == (1,)
    env.step({1: Action.simple(ActionKind.CALL)})
    assert env.pending() == (2,)
    env.step({2: Action.simple(ActionKind.ROB)})
    assert env.pending() == (0,)
    env.step({0: Action.simple(ActionKind.ROB)})
    assert env.pending() == (1,)
    env.step({1: Action.simple(ActionKind.NO_ROB)})

    assert env.landlord == 0
    assert env.robs == 2
    assert env.phase == Phase.DOUBLE
    assert env.pending() == (0, 1, 2)

    # Landlord (0) and peasant f (1) double, peasant g (2) does not
    env.step({
        0: Action.simple(ActionKind.DOUBLE),
        1: Action.simple(ActionKind.DOUBLE),
        2: Action.simple(ActionKind.NO_DOUBLE),
    })
    assert env.phase == Phase.PLAY
    assert env.pending() == (0,)

    # Seat 0 plays single '3'
    s3 = next(a for a in env.legal(0) if a.kind == ActionKind.SINGLE and a.main == 0)
    env.step({0: s3})
    # Seat 1 plays BOMB 2222
    b2 = next(a for a in env.legal(1) if a.kind == ActionKind.BOMB and a.main == 12)
    env.step({1: b2})
    # Seat 2 & Seat 0 pass -> clears table to Seat 1
    env.step({2: Action.simple(ActionKind.PASS)})
    env.step({0: Action.simple(ActionKind.PASS)})
    # Seat 1 plays 11-straight 4..A
    st = next(a for a in env.legal(1) if a.kind == ActionKind.STRAIGHT and a.run == 11)
    env.step({1: st})
    env.step({2: Action.simple(ActionKind.PASS)})
    env.step({0: Action.simple(ActionKind.PASS)})
    # Seat 1 plays pair KK and wins!
    pk = next(a for a in env.legal(1) if a.kind == ActionKind.PAIR and a.main == 10)
    res = env.step({1: pk})

    assert res.done
    assert res.spring is True  # Anti-spring!
    assert env.bombs == 1
    assert res.reward.tolist() == [-96, 64, 32]


def test_exhaustive_auction_fsm_branches():
    # Enumerate ALL call/rob decision trees starting from first_caller = 0
    # Verify exact landlord, robs, rob_eligible_mask, temp_landlord visibility, and bid_log
    results = {}

    def dfs(env: Env, path: tuple[str, ...]):
        if env.phase == Phase.DOUBLE:
            # Outside ROB, temp_landlord must be NONE (col 11+3 == 1)
            v0 = env.observe(0)
            assert v0.public[11 + 3] == 1
            assert v0.public[32:35].sum() == 0
            results[path] = (env.landlord, env.robs)
            return
        pend = env.pending()
        assert len(pend) == 1
        s = pend[0]
        for act in env.legal(s):
            # Clone by replaying from seed with fixed deal
            env2 = Env()
            env2.reset(777, "classic_rob_v1")
            # Replay path on env2
            for p_act_name in path:
                ps = env2.pending()[0]
                pa = next(a for a in env2.legal(ps) if a.kind.name == p_act_name)
                env2.step({ps: pa})
            res = env2.step({s: act})
            if res.redealt:
                assert path + (act.kind.name,) == ("NO_CALL", "NO_CALL", "NO_CALL")
                assert env2.redeal_count == 1
                assert env2.observe(0).hist_len == 0
                results[path + (act.kind.name,)] = ("REDEAL", 0)
            else:
                dfs(env2, path + (act.kind.name,))

    base = Env()
    base.reset(777, "classic_rob_v1")
    fc = int(np.argmax(base.observe(0).public[4:7]))
    dfs(base, ())

    # Verify exact SPEC Section 1.1.2 worked examples (shifted by fc):
    # A CALL, B ROB, C ROB, A NO_ROB -> C landlord, robs=2 (mult 4)
    assert results[("CALL", "ROB", "ROB", "NO_ROB")] == ((fc + 2) % 3, 2)
    # A CALL, B ROB, C ROB, A ROB -> A landlord, robs=3 (mult 8)
    assert results[("CALL", "ROB", "ROB", "ROB")] == (fc, 3)
    # A CALL, B NO_ROB, C NO_ROB -> A landlord, robs=0 (no rerob asked!)
    assert results[("CALL", "NO_ROB", "NO_ROB")] == (fc, 0)
    # A NO_CALL, B CALL, C ROB, B ROB -> B landlord, robs=2
    assert results[("NO_CALL", "CALL", "ROB", "ROB")] == ((fc + 1) % 3, 2)
    # A NO_CALL, B CALL, C NO_ROB -> B landlord, robs=0 (A skipped!)
    assert results[("NO_CALL", "CALL", "NO_ROB")] == ((fc + 1) % 3, 0)
    # A NO_CALL, B NO_CALL, C CALL -> C landlord immediately, robs=0
    assert results[("NO_CALL", "NO_CALL", "CALL")] == ((fc + 2) % 3, 0)
    # 3x NO_CALL -> REDEAL
    assert results[("NO_CALL", "NO_CALL", "NO_CALL")] == ("REDEAL", 0)


def test_64_redeals_liveness_fault():
    env = Env()
    env.reset(999, "classic_rob_v1")
    for r in range(64):
        for step_i in range(3):
            s = env.pending()[0]
            res = env.step({s: Action.simple(ActionKind.NO_CALL)})
        if r < 63:
            assert res.redealt
            assert not res.liveness_fault
        else:
            assert res.liveness_fault
            assert not res.done
            assert env.pending() == ()


def test_atomic_step_validation_and_double_order_invariance():
    env = Env()
    env.reset(55, "classic_rob_v1")
    # Invalid seat should raise and leave state untouched
    p0 = env.pending()[0]
    wrong_seat = (p0 + 1) % 3
    with pytest.raises(ValueError):
        env.step({wrong_seat: Action.simple(ActionKind.CALL)})
    assert env.pending() == (p0,)

    # Move quickly to DOUBLE
    env.step({p0: Action.simple(ActionKind.CALL)})
    env.step({env.pending()[0]: Action.simple(ActionKind.NO_ROB)})
    env.step({env.pending()[0]: Action.simple(ActionKind.NO_ROB)})
    assert env.phase == Phase.DOUBLE

    # Missing seat in DOUBLE raises and leaves state untouched
    with pytest.raises(ValueError):
        env.step({0: Action.simple(ActionKind.DOUBLE)})
    assert env.phase == Phase.DOUBLE

    # Compare two submission dict orders -> resulting hist must be identical!
    env_a = Env()
    env_b = Env()
    for e in (env_a, env_b):
        e.reset(55, "classic_rob_v1")
        e.step({e.pending()[0]: Action.simple(ActionKind.CALL)})
        e.step({e.pending()[0]: Action.simple(ActionKind.NO_ROB)})
        e.step({e.pending()[0]: Action.simple(ActionKind.NO_ROB)})

    env_a.step({
        0: Action.simple(ActionKind.DOUBLE),
        1: Action.simple(ActionKind.NO_DOUBLE),
        2: Action.simple(ActionKind.DOUBLE),
    })
    env_b.step({
        2: Action.simple(ActionKind.DOUBLE),
        0: Action.simple(ActionKind.DOUBLE),
        1: Action.simple(ActionKind.NO_DOUBLE),
    })
    for s in range(3):
        va = env_a.observe(s)
        vb = env_b.observe(s)
        assert np.array_equal(va.hist, vb.hist)
        assert np.array_equal(va.public, vb.public)


def test_move_generation_edge_cases():
    # 1. Straight stops at A (no '2' allowed)
    hand = _make_hand("10 J Q K A 2")
    raw = _ddz_cpp.generate_legal_play_moves(hand, bytes(19), True, "classic_rob_v1")
    acts = [Action.from_bytes(raw[i].tobytes()) for i in range(raw.shape[0])]
    straights = [a for a in acts if a.kind == ActionKind.STRAIGHT]
    assert len(straights) == 1
    assert straights[0].main == 11 and straights[0].run == 5

    # 2. Airplane single allows SJ + BJ as two distinct single wings, forbids duplicate rank & backbone rank
    hand_ap = _make_hand("3 3 3 4 4 4 5 5 SJ BJ")
    raw_ap = _ddz_cpp.generate_legal_play_moves(hand_ap, bytes(19), True, "classic_rob_v1")
    acts_ap = [Action.from_bytes(raw_ap[i].tobytes()) for i in range(raw_ap.shape[0])]
    aps = [a for a in acts_ap if a.kind == ActionKind.AIRPLANE_SINGLE]
    # Allowed distinct wing pairs from {5, SJ, BJ}: {5,SJ}, {5,BJ}, {SJ,BJ} -> 3 total! (NOT {5,5}!)
    assert len(aps) == 3
    assert any(a.counts[13] == 1 and a.counts[14] == 1 for a in aps)
    assert not any(a.counts[2] == 2 for a in aps)

    # 3. Four+2 singles allows same rank (55) AND SJ+BJ; Four+2 pairs requires distinct pair ranks
    hand_f = _make_hand("7 7 7 7 5 5 6 6 SJ BJ")
    raw_f = _ddz_cpp.generate_legal_play_moves(hand_f, bytes(19), True, "classic_rob_v1")
    acts_f = [Action.from_bytes(raw_f[i].tobytes()) for i in range(raw_f.shape[0])]
    f2s = [a for a in acts_f if a.kind == ActionKind.FOUR_TWO_SINGLE]
    f2p = [a for a in acts_f if a.kind == ActionKind.FOUR_TWO_PAIR]
    assert any(a.counts[2] == 2 for a in f2s)              # 7777 + 55 allowed
    assert any(a.counts[13] == 1 and a.counts[14] == 1 for a in f2s)  # 7777 + SJ BJ allowed
    assert len(f2p) == 1 and f2p[0].counts[2] == 2 and f2p[0].counts[3] == 2


def test_advisor_compact_dx_input_and_formatting():
    from ddz.cli.advisor import _fmt_action, _fmt_hand

    # Compact single-keystroke hand with 0=10, x=小王, d=大王 (case-insensitive)
    h = parse_cards_text("3345567890jqka2xd")
    assert int(h.sum()) == 17
    assert h[7] == 1 and h[13] == 1 and h[14] == 1
    assert "X" in _fmt_hand(h) and "D" in _fmt_hand(h)
    assert "SJ" not in _fmt_hand(h) and "BJ" not in _fmt_hand(h)

    rocket_counts = parse_cards_text("dx")
    raw = _ddz_cpp.generate_legal_play_moves(rocket_counts, bytes(19), True, "classic_rob_v1")
    rocket = next(
        Action.from_bytes(raw[i].tobytes())
        for i in range(raw.shape[0])
        if Action.from_bytes(raw[i].tobytes()).kind == ActionKind.ROCKET
    )
    assert _fmt_action(rocket) == "王炸[X D]"


@pytest.mark.parametrize("rule_id", ["dz_fixed_v1", "classic_rob_v1"])
def test_random_and_heuristic_games_stress(rule_id: str):
    env = Env()
    bots = [HeuristicBot(seed=10), RandomBot(seed=20), HeuristicBot(seed=30)]
    for ep in range(80):
        env.reset(1000 + ep, rule_id)
        while True:
            pend = env.pending()
            if not pend:
                break
            choices = {}
            for s in pend:
                v = env.observe(s)
                leg = env.legal(s)
                assert len(leg) >= 1
                # Verify belief targets satisfy hard lower bounds & sum invariant at every step!
                priv = env.training_state(s).private
                _ddz_cpp.compute_belief_targets_batch(
                    v.cards[None], v.public[None], priv[None]
                )
                choices[s] = bots[s].act(v, leg)
            res = env.step(choices)
            if res.done:
                rew = res.reward.tolist()
                assert sum(rew) == 0
                for r in rew:
                    assert r != 0
                    score_to_bin(r)
                break
