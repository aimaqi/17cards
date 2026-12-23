from __future__ import annotations

import numpy as np
import pytest

from ddz import _ddz_cpp
from ddz.bots import HeuristicBot, RandomBot
from ddz.env.env import Env
from ddz.env.rules import load_rule_spec, parse_cards_text, score_to_bin, value_support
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


def _classic_deal(first: int) -> Deal:
    return Deal(
        hands=tuple(tuple(_make_hand(h)) for h in (
            "333444553456789TJ", "5666777888999TTTJ", "JJQQQKKKAAA2222XD",
        )),
        bottom=tuple(_make_hand("QKA")),
        first_caller=first,
    )


@pytest.mark.parametrize("first", range(3))
@pytest.mark.parametrize("seats,actions,winner,multiplier", [
    # A, B, C are in call order. A previous NO_CALL removes a seat from the rob order.
    ("ABC",  "CALL NO_ROB NO_ROB",      "A", 1),
    ("ABCA", "CALL ROB NO_ROB NO_ROB",  "B", 2),
    ("ABCA", "CALL ROB NO_ROB ROB",     "A", 4),
    ("ABCA", "CALL NO_ROB ROB NO_ROB",  "C", 2),
    ("ABCA", "CALL NO_ROB ROB ROB",     "A", 4),
    ("ABCA", "CALL ROB ROB NO_ROB",     "C", 4),
    ("ABCA", "CALL ROB ROB ROB",        "A", 8),
    ("ABC",  "NO_CALL CALL NO_ROB",     "B", 1),
    ("ABCB", "NO_CALL CALL ROB NO_ROB", "C", 2),
    ("ABCB", "NO_CALL CALL ROB ROB",    "B", 4),
    ("ABC",  "NO_CALL NO_CALL CALL",    "C", 1),
    ("ABC",  "NO_CALL NO_CALL NO_CALL", None, 0),
])
def test_exhaustive_auction_fsm_branches(first, seats, actions, winner, multiplier):
    from ddz.env.public_tracker import PublicTableTracker

    env = Env()
    env.reset(777, "classic_rob_v1", deal=_classic_deal(first))
    tracker = PublicTableTracker()
    tracker.start_classic_deal(env.hand_of(0), first_caller=first)
    seat = {name: (first + i) % 3 for i, name in enumerate("ABC")}
    eligible = {0, 1, 2}
    for name, action in zip(seats, actions.split(), strict=True):
        s = seat[name]
        assert env.pending() == (s,) and tracker.current_seat == s
        public = env.observe(0).public
        assert np.array_equal(public, tracker.build_policy_view().public)
        if action in ("ROB", "NO_ROB"):
            assert env.phase == tracker.phase == Phase.ROB
            assert set(np.flatnonzero(public[32:35])) == eligible
            eligible.remove(s)
        elif action == "NO_CALL":
            eligible.remove(s)
        result = env.step({s: Action.simple(ActionKind[action])})
        status = tracker.apply_auction(s, action in ("CALL", "ROB"))
        assert env.robs == tracker.robs

    if winner is None:
        assert result.redealt and status == "redeal"
        assert env.redeal_count == 1 and env.observe(0).hist_len == 0
        return

    assert status == "need_bottom" and env.phase == tracker.phase == Phase.DOUBLE
    assert env.landlord == tracker.landlord == seat[winner]
    assert 1 << env.robs == multiplier
    tracker.reveal_bottom(env.public_bottom)
    public = env.observe(0).public
    assert np.array_equal(public, tracker.build_policy_view().public)
    assert public[14] == 1 and not public[32:35].any()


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

    # 2. The pair of fives can be used as two single wings, as can both jokers.
    hand_ap = _make_hand("3 3 3 4 4 4 5 5 SJ BJ")
    raw_ap = _ddz_cpp.generate_legal_play_moves(hand_ap, bytes(19), True, "classic_rob_v1")
    acts_ap = [Action.from_bytes(raw_ap[i].tobytes()) for i in range(raw_ap.shape[0])]
    aps = [a for a in acts_ap if a.kind == ActionKind.AIRPLANE_SINGLE]
    assert len(aps) == 4
    assert {(a.counts[2], a.counts[13], a.counts[14]) for a in aps} == {
        (2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)
    }

    # 3. Four+2 singles allows same rank (55) AND SJ+BJ; Four+2 pairs requires distinct pair ranks
    hand_f = _make_hand("7 7 7 7 5 5 6 6 SJ BJ")
    raw_f = _ddz_cpp.generate_legal_play_moves(hand_f, bytes(19), True, "classic_rob_v1")
    acts_f = [Action.from_bytes(raw_f[i].tobytes()) for i in range(raw_f.shape[0])]
    f2s = [a for a in acts_f if a.kind == ActionKind.FOUR_TWO_SINGLE]
    f2p = [a for a in acts_f if a.kind == ActionKind.FOUR_TWO_PAIR]
    assert any(a.counts[2] == 2 for a in f2s)              # 7777 + 55 allowed
    assert any(a.counts[13] == 1 and a.counts[14] == 1 for a in f2s)  # 7777 + SJ BJ allowed
    assert len(f2p) == 1 and f2p[0].counts[2] == 2 and f2p[0].counts[3] == 2


@pytest.mark.parametrize("rule_id", ["classic_rob_v1", "dz_fixed_v1"])
def test_airplane_single_repeated_wings(rule_id: str):
    def whole_hand(cards: str, table: Action | None = None) -> list[Action]:
        hand = _make_hand(cards)
        moves = _ddz_cpp.generate_legal_play_moves(
            hand, table.raw if table else bytes(19), table is None, rule_id
        )
        actions = (Action.from_array(row) for row in moves)
        return [a for a in actions if a.counts == tuple(hand)]

    (lead,) = whole_hand("33344455")
    assert load_rule_spec(rule_id).allow_dup_airplane_single_wings
    assert (lead.kind, lead.main, lead.run, lead.n) == (ActionKind.AIRPLANE_SINGLE, 1, 2, 8)
    (higher,) = whole_hand("66677788", lead)
    assert _ddz_cpp.action_beats(higher.raw, lead.raw)
    assert not whole_hand("333444AA", higher)  # Higher wings cannot beat a higher backbone.
    assert not whole_hand("66677788899J", lead)  # Longer backbone.
    assert not whole_hand("6667778899", lead)  # Pair wings are a different kind.
    assert not whole_hand("33334445")  # Fourth 3 cannot be its own wing.
    assert not whole_hand("3334445555")  # Four fives cannot supply two distinct pairs.
    (longer,) = whole_hand("333444555667")
    assert (longer.kind, longer.run) == (ActionKind.AIRPLANE_SINGLE, 3)


@pytest.mark.parametrize("first,rob_choices,multiplier", [
    (0, (False, False), 1),
    (2, (True, False, False), 2),
    (0, (True, False, True), 4),
    (0, (True, True, True), 8),
])
def test_classic_airplane_repeated_wings_finish(first, rob_choices, multiplier):
    # The landlord leads a 12-card straight, leaving 33344455 to go out.
    env = Env()
    env.reset(123, "classic_rob_v1", deal=_classic_deal(first))
    env.step({first: Action.simple(ActionKind.CALL)})
    for rob in rob_choices:
        env.step({env.pending()[0]: Action.simple(ActionKind.ROB if rob else ActionKind.NO_ROB)})
    assert env.landlord == 0
    env.step({s: Action.simple(ActionKind.NO_DOUBLE) for s in range(3)})
    env.step({0: next(a for a in env.legal(0) if a.kind == ActionKind.STRAIGHT and a.run == 12)})
    for s in (1, 2):
        env.step({s: Action.simple(ActionKind.PASS)})
    remaining = tuple(_make_hand("33344455"))
    (finish,) = [a for a in env.legal(0) if a.counts == remaining]
    assert finish.kind == ActionKind.AIRPLANE_SINGLE
    result = env.step({0: finish})
    assert result.done and result.spring and env.bombs == 0
    assert result.reward.tolist() == [4 * multiplier, -2 * multiplier, -2 * multiplier]


def test_advisor_accepts_airplane_repeated_wings_and_can_follow():
    from ddz.env.public_tracker import PublicTableTracker

    tracker = PublicTableTracker()
    tracker.start_classic_deal(_make_hand("666777889TJQKA2XD"), first_caller=2)
    tracker.apply_auction(2, True)
    tracker.apply_auction(0, False)
    tracker.apply_auction(1, False)
    tracker.reveal_bottom(_make_hand("345"))
    tracker.apply_doubles((False, False, False))
    (lead,) = tracker.match_opponent_play(2, _make_hand("33344455"))
    tracker.apply_play(2, lead)
    reply = tuple(_make_hand("66677788"))
    assert any(a.counts == reply for a in tracker.legal_for_me())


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


def test_cli_q_plays_queen_and_exit_quits(monkeypatch):
    import argparse
    import pytest
    from ddz.cli.advisor import run_advisor
    from ddz.cli.play import prompt_human_play

    # 1. play.py: 'q' plays single Q, 'a' plays single A, 'exit' raises KeyboardInterrupt
    hand = parse_cards_text("Q A 2")
    raw = _ddz_cpp.generate_legal_play_moves(hand, bytes(19), True, "classic_rob_v1")
    legal = [Action.from_bytes(raw[i].tobytes()) for i in range(raw.shape[0])]

    monkeypatch.setattr("builtins.input", lambda _: "q")
    act_q = prompt_human_play(legal, [])
    assert act_q.kind == ActionKind.SINGLE and act_q.counts == tuple(parse_cards_text("Q").tolist())

    monkeypatch.setattr("builtins.input", lambda _: "a")
    act_a = prompt_human_play(legal, [])
    assert act_a.kind == ActionKind.SINGLE and act_a.counts == tuple(parse_cards_text("A").tolist())

    monkeypatch.setattr("builtins.input", lambda _: "exit")
    with pytest.raises(KeyboardInterrupt):
        prompt_human_play(legal, [])

    # 2. advisor.py: typing 'q' for my play and opponent play must record Q (NOT exit); 'exit' exits cleanly
    inputs = iter([
        "3345567890JQQKA2X",  # 17 cards (contains Q)
        "0",                  # seat 0 calls first
        "1",                  # seat 0 calls
        "0",                  # seat 1 no rob
        "0",                  # seat 2 no rob
        "44Q",                # 3 bottom cards (seat 0 is landlord, leads first)
        "",                   # no doubles
        "q",                  # seat 0 plays single Q (must NOT exit!)
        "",                   # seat 1 pass
        "",                   # seat 2 pass
        "3",                  # seat 0 leads single 3
        "q",                  # seat 1 (opponent) plays single Q (must NOT exit!)
        "",                   # seat 2 pass
        "exit",               # seat 0 exits cleanly
    ])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    args = argparse.Namespace(
        checkpoint="__nonexistent_init__.pt",
        arch="small_v1",
        rule="classic_rob_v1",
        search_profile="none",
        watchdog=False,
        device="cpu",
        farmer_cover=None,
        finish_guard=False,
        seed=42,
    )
    run_advisor(args)
    # Every input up to and including 'exit' must have been consumed (meaning 'q' did NOT abort early)
    with pytest.raises(StopIteration):
        next(inputs)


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
