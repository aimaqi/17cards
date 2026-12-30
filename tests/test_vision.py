"""Screen recognition and event synchronization. Video tests use a private local MP4."""
from dataclasses import replace
from pathlib import Path
import random

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from ddz.env.rules import parse_cards_text
from ddz.env.types import ActionKind, Phase
from ddz.env.env import Env
from ddz.vision.reader import BIDS, DOUBLES, RANKS, Reading, TableReader
from ddz.vision.source import parse_region, video_frames
from ddz.vision.table import VisionTable


HAND = "22AKQQ99776663333"
FIRST = "DX2KKQJJJT9764433"
VIDEO = Path(__file__).resolve().parents[1] / "cv" / "12月26日 (1).mp4"
VIDEO_DEC30 = Path(__file__).resolve().parents[1] / "cv" / "12月30日.mp4"


def stable(table, **kwargs):
    frame = Reading(**kwargs)
    table.observe(frame)
    return table.observe(frame)


def test_auction_redeal_and_immediate_rob():
    table = VisionTable()
    frame = Reading(hand=FIRST, covered=True, prompt=Phase.CALL, clock=0)
    assert not table.observe(frame)
    assert not table.ready
    table.observe(None)
    assert not table.observe(frame)
    assert table.observe(frame) and table.ready
    assert not table.observe(frame) and not table.ready
    stable(table, hand=FIRST, covered=True, actions=("不叫", "不叫", "不叫"))
    assert table.initial is None
    # Start from the first visible prompt with both opponents already done.
    stable(table, hand=HAND, covered=True, clock=0, prompt=Phase.ROB,
           actions=(None, "叫地主", "不抢"))
    assert table.ready and table.tracker.phase == Phase.ROB
    assert table.tracker.first_caller == 1 and table.tracker.bid_log == [(1, 1), (2, 2)]
    stable(table, actions=("不抢", "叫地主", "不抢"))
    assert table.tracker.landlord == 1
    stable(table, hand=HAND, bottom="333", prompt=Phase.DOUBLE, clock=0)
    assert table.warning and not table.ready and not table.tracker.bottom_revealed
    stable(table, hand=HAND, bottom="744", prompt=Phase.DOUBLE, clock=0,
           actions=(None, "加倍", "不加倍"))
    assert table.ready
    assert table.tracker.build_policy_view().public[39:48].tolist() == [1, 0, 0] * 3
    stable(table, actions=("不加倍", None, None))
    assert table.tracker.double_mult == [1, 2, 1]


def test_caller_can_rob_back_and_lead_with_twenty_cards():
    table = VisionTable()
    stable(table, hand=HAND, covered=True, clock=0, prompt=Phase.CALL)
    stable(table, actions=("叫地主", "抢地主", "不抢"))
    stable(table, hand=HAND, covered=True, clock=0, prompt=Phase.ROB,
           actions=(None, "抢地主", "不抢"))
    assert table.ready and table.tracker.robs == 1
    stable(table, actions=("抢地主", "抢地主", "不抢"))
    assert table.tracker.landlord == 0
    stable(table, hand=HAND+"744", bottom="744", prompt=Phase.DOUBLE, clock=0)
    assert table.ready
    stable(table, actions=("加倍", "不加倍", "加倍"))
    stable(table, hand=HAND+"744", prompt=Phase.PLAY, clock=0)
    assert table.ready and table.tracker.hand_sizes == [20, 17, 17]
    assert table.tracker.double_mult == [2, 1, 2]
    assert all(a.kind != ActionKind.PASS for a in table.tracker.legal_for_me())


def _playing():
    table = VisionTable()
    for cmd in ("start 1 " + HAND, "1", "0", "0", "744", "000"):
        table.command(cmd)
    return table


def test_ignore_flicker_stale_actions_wrong_hand_and_follow_actual_play():
    table = _playing()
    table.observe(Reading(actions=(None, "444", None)))
    stable(table, hand=HAND, actions=(None, "44", None))
    assert table.tracker.hand_sizes == [17, 18, 17]
    stable(table, hand=HAND, actions=(None, "44", "33"), clock=0, prompt=Phase.PLAY)
    assert table.warning and not table.ready and table.tracker.current_seat == 2
    stable(table, hand=FIRST, actions=(None, "44", "99"), clock=0, prompt=Phase.PLAY)
    assert table.warning and not table.ready
    stable(table, hand=HAND, actions=(None, "44", "99"), clock=0, prompt=Phase.PLAY)
    assert table.ready
    after = HAND.replace("QQ", "")
    stable(table, hand=after, actions=("QQ", None, "99"), clock=1)
    assert np.array_equal(table.tracker.my_hand, parse_cards_text(after))
    stable(table, actions=("QQ", "p", "p"))
    assert table.tracker.current_seat == 0 and table.tracker.table_owner == -1
    before = list(table.tracker.hist)
    for _ in range(5):
        stable(table, actions=("QQ", "p", "p"))
    assert before == table.tracker.hist
    stable(table, clock=0, prompt=Phase.PLAY, hand=after, actions=(None, "p", "p"))
    assert table.ready


def test_manual_fix_pauses_before_old_frame_can_be_applied():
    table = _playing()
    table.command("4")
    table.command("undo")
    stable(table, actions=(None, "4", None))
    assert table.paused and table.tracker.hand_sizes[1] == 20
    table.command("44")
    with pytest.raises(ValueError):
        table.command("3")
    table.command("go")
    stable(table, hand=HAND, actions=(None, "44", "99"), clock=0, prompt=Phase.PLAY)
    assert table.ready
    assert table.tracker.hand_sizes == [17, 18, 15]
    table.command("reset")
    assert table.initial is None


def test_hand_difference_requires_stable_loss_and_next_clock():
    table = _playing()
    stable(table, hand=HAND, actions=(None, "44", "99"), clock=0, prompt=Phase.PLAY)
    after = HAND.replace("QQ", "")
    stable(table, hand=after)
    assert table.tracker.current_seat == 0
    stable(table, hand=HAND, clock=1)
    assert table.tracker.current_seat == 0
    stable(table, hand=after, clock=1)
    last, seat = table.tracker.hist[-1]
    assert seat == 0 and last.counts == tuple(parse_cards_text("QQ"))


@pytest.mark.parametrize("seat", range(3))
def test_action_masks_and_alignment(seat):
    r = TableReader()
    for word in (*BIDS, *DOUBLES, "p"):
        image = np.zeros((810, 1440), np.uint8)
        template = r.words[word]
        h, w = template.shape
        x = (720 - w//2, 1068 - w, 373)[seat]
        y = (510, 396, 396)[seat] - h//2
        image[y:y+h, x:x+w] = template
        assert r._word(image, seat) == word


def test_card_widths_all_ranks_and_partial_occlusion():
    r = TableReader()
    for height in (41, 35, 19):
        for rank, template in zip(RANKS, r.ranks[height]):
            canvas = np.full((150, 150), 245, np.uint8)
            h, w = template.shape
            canvas[50:50+h, 50:50+w] = template
            image = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
            assert r._rank(image, canvas, 50+w//2, 50+h//2, height) == rank
            assert r._row(image, canvas, 50+w//2, 50+h//2, 45, 2, height) is None


def test_region_and_window_validation():
    assert parse_region("84,148,1440,810") == (84, 148, 1440, 810)
    for invalid in ("10,20,30", "0,0,960,960", "0,0,0,0"):
        with pytest.raises(ValueError):
            parse_region(invalid)
    blank = np.zeros((810, 1440, 3), np.uint8)
    assert TableReader().read(blank) is None
    with pytest.raises(ValueError):
        TableReader((84, 148, 1440, 810)).read(blank)


@pytest.mark.parametrize("x", [1017, 425])
def test_effects_and_arbitrary_skins_cannot_advance_turn(x):
    reader = TableReader((0, 0, 1440, 810))
    image = np.zeros((810, 1440, 3), np.uint8)
    image[340:430, x-50:x+50] = (20, 169, 255)
    assert reader.read(image).clock is None
    cv2.circle(image, (x, 384), 33, (0, 120, 255), 5)
    assert reader.read(image).clock is None
    for seed in range(4):
        image[344:424, x-40:x+40] = np.random.default_rng(seed).integers(
            0, 256, (80, 80, 3), dtype=np.uint8)
        raw = reader.read(image)
        assert raw.turn is None and raw.actions == (None, None, None)


def test_badges_cover_every_value_and_reject_empty():
    reader = TableReader()
    gray = np.zeros((810, 1440), np.uint8)
    scale = 1272 / 1440
    for cx in (293, 1147):
        assert reader._count(gray, cx) is None
        for n, badge in enumerate(reader.badges):
            gray[402:424, cx-14:cx+14] = badge
            expected = 1 if n == 21 else n
            assert reader._count(gray, cx) == expected
            if n <= 20:
                small = cv2.resize(badge, (round(28*scale), round(22*scale)), interpolation=cv2.INTER_AREA)
                gray[402:424, cx-14:cx+14] = cv2.resize(small, (28, 22), interpolation=cv2.INTER_LINEAR)
                assert reader._count(gray, cx) == expected


def test_landlord_twenty_card_shifted_hand_geometry():
    reader = TableReader()
    image = np.zeros((810, 1440, 3), np.uint8)
    left = 252
    width = 1000
    image[607:714, left:left+width] = (245, 245, 245)
    ranks = "222AKKQQTT9987555333"
    assert len(ranks) == 20
    for i, ch in enumerate(ranks):
        tpl = reader.ranks[41][RANKS.index(ch)]
        h, w = tpl.shape
        cx = round(left + 25.5 + 46.15 * i)
        top = 623 - h // 2
        image[top:top+h, cx-w//2:cx-w//2+w] = cv2.cvtColor(tpl, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    assert reader._hand(image, gray) == ranks


def test_straight_animation_grace_waits_without_false_stop_then_freezes():
    table = _playing()
    # Landlord leads a 5-card straight (animation takes ~0.8 s before cards land).
    for _ in range(9):
        table.observe(Reading(hand=HAND, hand_counts=(17, 15, 17)))
    assert not table.paused and table.tracker.current_seat == 1
    stable(table, hand=HAND, actions=(None, "87654", None), hand_counts=(17, 15, 17))
    assert not table.paused and table.tracker.current_seat == 2 and table.tracker.hand_sizes == [17, 15, 17]
    # If cards never arrive within anim_grace, still freeze cleanly.
    table2 = _playing()
    for _ in range(table2.anim_grace + 2):
        table2.observe(Reading(hand=HAND, hand_counts=(17, 15, 17)))
    assert table2.paused and table2.tracker.current_seat == 1


@pytest.mark.parametrize("seat", [0, 1, 2])
def test_pass_inferred_only_after_advancement_with_stable_size(seat):
    table = _playing()
    stable(table, clock=2, actions=(None, "44", None), hand_counts=(17, 18, 17))
    if seat != 2:
        stable(table, clock=0, actions=(None, "44", "99"), hand_counts=(17, 18, 15))
    if seat == 1:
        stable(table, clock=1, actions=("QQ", None, "99"), hand_counts=(15, 18, 15))
    assert table.tracker.current_seat == seat
    before = len(table.tracker.hist)
    counts = tuple(table.tracker.hand_sizes)
    stable(table, clock=seat, hand_counts=counts)
    stable(table, clock=(seat+1) % 3)
    assert len(table.tracker.hist) == before
    messages = stable(table, clock=(seat+1) % 3, hand_counts=counts)
    assert len(table.tracker.hist) == before+1
    assert table.tracker.hist[-1][0].kind == ActionKind.PASS
    assert "自动补录" in messages[0] and not table.paused


def test_missed_lead_and_decreased_counts_never_pass():
    table = _playing()
    stable(table, clock=2, hand_counts=(17, 20, 17))
    assert len(table.tracker.hist) == 6
    stable(table, clock=2, hand_counts=(17, 18, 17), actions=(None, "44", None))
    for _ in range(6):
        stable(table, clock=0, prompt=Phase.PLAY, hand=HAND, hand_counts=(17, 18, 13))
    assert table.paused and not table.ready and table.tracker.current_seat == 2
    assert len(table.tracker.hist) == 7


def test_clock_wrap_locks_out_even_legal_new_cards_and_restores_on_repair():
    table = _playing()
    stable(table, clock=2, hand_counts=(17, 18, 17))
    stable(table, clock=0, hand_counts=(17, 18, 17))
    messages = stable(table, clock=1, hand_counts=(17, 18, 17))
    assert table.paused and "下家" in messages[0]
    stable(table, clock=2, actions=(None, "55", None), hand_counts=(17, 16, 17))
    assert len(table.tracker.hist) == 6
    with pytest.raises(ValueError):
        table.command("go")
    table.command("44")
    table.command("go")
    stable(table, clock=2, hand_counts=(17, 18, 17))
    assert not table.paused and table.tracker.hand_sizes == [17, 18, 17]
    assert table.tracker.hist[-1][0].counts == tuple(parse_cards_text("44"))


def test_unknown_counts_and_repeated_drop_freeze_then_fresh_deal_recovers():
    for counts in ((None, None, None), (17, 18, 17)):
        table = _playing()
        stable(table, clock=2, hand_counts=counts)
        if counts[1] is None:
            stable(table, clock=1)
        else:
            stable(table, clock=2, actions=(None, "5555", None), hand_counts=(17, 16, 17))
        assert table.paused and len(table.tracker.hist) == 6
        stable(table, hand=FIRST, covered=True, clock=0, prompt=Phase.CALL)
        assert not table.paused and table.ready and table.initial == FIRST
        assert table.tracker.hist == []


def test_missing_clock_skin_does_not_allow_a_later_loss_to_fill_the_gap():
    table = _playing()
    stable(table, clock=2, actions=(None, "44", None), hand_counts=(17, 18, 17))
    # The upper player's action is unknown, but our hand has already changed.
    stable(table, hand_counts=(15, 18, 17))
    stable(table, hand_counts=(15, 18, 15), actions=(None, None, "AA"))
    assert table.paused and len(table.tracker.hist) == 7


def test_buttons_and_visible_bids_are_enough_to_start_without_a_clock():
    table = VisionTable()
    stable(table, hand=HAND, covered=True, prompt=Phase.CALL, actions=(None, "不叫", None))
    assert table.initial is None and not table.ready
    stable(table, hand=HAND, covered=True, prompt=Phase.ROB, actions=(None, "叫地主", "不抢"))
    assert table.ready and table.tracker.first_caller == 1
    assert table.tracker.bid_log == [(1, 1), (2, 2)]


def test_clockless_prompt_does_not_overwrite_a_gap_with_new_cards():
    table = _playing()
    stable(table, hand=HAND, hand_counts=(17, 20, 17))
    stable(table, hand=HAND, prompt=Phase.PLAY, hand_counts=(17, None, 17))
    assert not table.ready and not table.paused
    stable(table, hand=HAND, actions=(None, "44", None), hand_counts=(17, 18, 17))
    assert table.paused and len(table.tracker.hist) == 6
    stable(table, hand=FIRST, covered=True, prompt=Phase.CALL, actions=(None, None, "不叫"))
    assert table.ready and not table.paused and table.tracker.first_caller == 2


def test_clockless_advice_waits_for_badge_and_accepts_hidden_own_play():
    table = _playing()
    stable(table, hand=HAND, actions=(None, "44", None), hand_counts=(17, 18, 17))
    stable(table, hand=HAND, prompt=Phase.PLAY, actions=(None, "44", "99"),
           hand_counts=(17, None, 15))
    assert not table.ready and not table.paused
    table.observe(Reading(hand=HAND, prompt=Phase.PLAY, hand_counts=(17, 18, 15)))
    assert table.ready
    after = HAND.replace("QQ", "")
    stable(table, hand=after, hand_counts=(15, 18, 15))
    assert table.tracker.current_seat == 0
    table.observe(Reading(hand=after, hand_counts=(15, 18, 15)))
    assert table.tracker.hist[-1][0].counts == tuple(parse_cards_text("QQ"))


def test_clockless_pass_for_each_seat_and_immediate_advice():
    table = _playing()
    stable(table, hand=HAND, actions=(None, "44", None), hand_counts=(17, 18, 17))
    # Upper player passed. The buttons and both unchanged counts confirm it.
    log = stable(table, hand=HAND, prompt=Phase.PLAY, hand_counts=(17, 18, 17))
    assert table.ready and "上家 不出" in log[0] and "自动补录" in log[0]
    # Our buttons disappearing or a flash hiding the old cards is insufficient.
    for _ in range(4):
        stable(table, hand=HAND, hand_counts=(17, 18, 17))
    assert table.tracker.current_seat == 0 and not table.paused
    log = stable(table, hand=HAND, actions=(None, "55", None), hand_counts=(17, 16, 17))
    assert "你 不出" in log[0] and "自动补录" in log[0] and log[1] == "下家 55"
    stable(table, hand=HAND, prompt=Phase.PLAY, actions=(None, "55", "TT"),
           hand_counts=(17, 16, 15))
    after = HAND.replace("QQ", "")
    stable(table, hand=after, actions=("QQ", None, "TT"), hand_counts=(15, 16, 15))
    log = stable(table, hand=after, prompt=Phase.PLAY, actions=(None, None, "AA"),
                 hand_counts=(15, 16, 13))
    assert "下家 不出" in log[0] and "自动补录" in log[0]
    assert table.ready and table.tracker.hand_sizes == [15, 16, 13]


def test_two_missing_passes_same_lead_requires_a_new_play_area_and_count_drop():
    table = _playing()
    stable(table, hand=HAND, actions=(None, "4", None), hand_counts=(17, 19, 17))
    # An effect hides and then restores the previous card without a loss.
    stable(table, hand=HAND, hand_counts=(17, 19, 17))
    stable(table, hand=HAND, actions=(None, "4", None), hand_counts=(17, 19, 17))
    assert len(table.tracker.hist) == 7
    stable(table, hand=HAND, hand_counts=(17, 19, 17))
    log = stable(table, hand=HAND, actions=(None, "4", None), hand_counts=(17, 18, 17))
    assert sum("自动补录" in msg for msg in log) == 2 and log[-1] == "下家 4"
    assert [s for _, s in table.tracker.hist[6:]] == [1, 2, 0, 1]
    table.command("undo")
    assert len(table.tracker.hist) == 9 and table.tracker.table_owner == -1


@pytest.mark.parametrize("cards,remaining,upper", [("34", 16, 17), ("55", 15, 17),
                                                    ("55", 16, None), ("55", 16, 16)])
def test_clockless_inconsistent_chain_commits_nothing(cards, remaining, upper):
    table = _playing()
    stable(table, hand=HAND, actions=(None, "44", None), hand_counts=(17, 18, 17))
    before = list(table.tracker.hist)
    for _ in range(5):
        stable(table, hand=HAND, actions=(None, cards, None), hand_counts=(17, remaining, upper))
    assert table.paused and table.tracker.hist == before
    assert table.tracker.current_seat == 2 and table.tracker.table_owner == 1


def test_clockless_gap_blocks_next_round_and_allows_manual_recovery():
    table = _playing()
    stable(table, hand=HAND, hand_counts=(17, 18, 17))
    stable(table, hand=HAND, hand_counts=(17, 16, 17), actions=(None, "5555", None))
    assert table.paused and table.repair == 6
    with pytest.raises(ValueError):
        table.command("go")
    table.command("44")
    table.command("p")
    table.command("p")
    table.command("go")
    stable(table, hand=HAND, hand_counts=(17, 16, 17), actions=(None, "55", None))
    assert not table.paused and table.tracker.hand_sizes == [17, 16, 17]
    assert table.tracker.current_seat == 2 and len(table.tracker.hist) == 10


def test_clockless_manual_ahead_of_display_and_late_animation():
    table = _playing()
    table.command("44")
    for _ in range(8):
        stable(table, hand=HAND, hand_counts=(17, 20, 17))
    stable(table, hand=HAND, actions=(None, "44", None), hand_counts=(17, 18, 17))
    assert not table.manual and not table.paused
    stable(table, hand=HAND, hand_counts=(17, 18, 15))
    stable(table, hand=HAND, prompt=Phase.PLAY, hand_counts=(17, 18, 15))
    assert not table.ready and not table.paused
    stable(table, hand=HAND, prompt=Phase.PLAY, hand_counts=(17, 18, 15),
           actions=(None, "44", "99"))
    assert table.ready and not table.paused and len(table.tracker.hist) == 8


def test_video_loss_during_gap_and_repair_validation():
    table = _playing()
    stable(table, clock=2, hand_counts=(17, 18, 17))
    for _ in range(10):
        table.observe(None)
    assert table.paused
    with pytest.raises(ValueError, match="2 张"):
        table.command("4")
    table.command("44")
    table.command("go")
    stable(table, clock=0, prompt=Phase.PLAY, hand=HAND, hand_counts=(17, 18, 15),
           actions=(None, "44", "99"))
    assert table.ready and table.tracker.hand_sizes == [17, 18, 15]


def test_transient_count_drop_does_not_force_repair():
    table = _playing()
    stable(table, clock=1, hand_counts=(17, 18, 17))
    for _ in range(6):
        stable(table, clock=1, hand_counts=(17, 20, 17))
    assert not table.paused and not table.pending and len(table.tracker.hist) == 6


def test_delayed_label_and_early_manual_entry():
    table = _playing()
    for _ in range(4):
        table.observe(Reading(clock=2, hand_counts=(17, 18, 17)))
    stable(table, clock=2, actions=(None, "44", None), hand_counts=(17, 18, 17))
    assert table.tracker.current_seat == 2 and not table.paused
    table.command("99")
    for _ in range(10):
        stable(table, clock=2, hand_counts=(17, 18, 17))
    assert not table.paused and len(table.tracker.hist) == 8
    stable(table, hand=HAND, prompt=Phase.PLAY, clock=0, hand_counts=(17, 18, 15),
           actions=(None, "44", "99"))
    assert table.ready and not table.paused and len(table.tracker.hist) == 8


@pytest.mark.parametrize("cards,count,strong,accepted", [
    ("44", 18, True, True), ("44", 18, False, False), ("4", 18, True, False),
    ("44", None, True, False), ("34", 18, True, False)])
def test_single_frame_play_requires_independent_evidence_and_legality(cards, count, strong, accepted):
    table = _playing()
    counts = (17, count, 17)
    table.observe(Reading(clock=2, hand_counts=counts, actions=(None, cards, None),
                          strong_play=(False, strong, False)))
    table.observe(Reading(clock=2, hand_counts=counts))
    assert (table.tracker.current_seat == 2) == accepted


@pytest.mark.skipif(not VIDEO.is_file(), reason="local desktop recording not distributed")
def test_dec26_video_end_to_end():
    reader = TableReader()
    table = VisionTable()
    hidden = VisionTable()
    repairs = 0
    turns, starts, seen_counts = [], [], [set(), set(), set()]
    # Badge changes precede cards landing by several frames. Check the
    # independent visual timeline as well as the committed action history.
    changes = {
        1: [(26, 20), (28, 18), (41.2, 16), (56.9, 12), (69.2, 7), (75.5, 6),
            (83.4, 5), (87.6, 1), (92.9, 0)],
        2: [(26, 17), (30.1, 15), (45.2, 11), (50.5, 6), (78.4, 5), (85.4, 4)],
    }
    for seconds, frame in video_frames(str(VIDEO), 10):
        old = table.initial
        raw = reader.read(frame)
        table.observe(raw)
        blind = replace(raw, clock=None, actions=tuple(None if a == "p" else a
                                                      for a in raw.actions)) if raw else None
        repairs += sum("自动补录" in msg for msg in hidden.observe(blind))
        assert not hidden.warning and not hidden.paused, (seconds, hidden.warning)
        assert hidden.ready == table.ready
        if hidden.ready:
            assert hidden.tracker.hist == table.tracker.hist
        assert not table.paused and not table.warning, (seconds, table.warning)
        if 45.5 <= seconds <= 46.8:
            assert raw.clock != 1
        if 26 <= seconds < 93.3:
            for seat in (1, 2):
                visible = raw.hand_counts[seat]
                if visible is None:
                    continue
                timeline = changes[seat]
                when, expected = next((t, n) for t, n in reversed(timeline) if seconds >= t)
                assert visible == expected, (seconds, seat, visible)
                seen_counts[seat].add(visible)
                if seconds - when >= .45 or table.ready:
                    assert visible == table.tracker.hand_sizes[seat]
        if table.initial and old != table.initial:
            starts.append(table.initial)
        if table.ready:
            turns.append((table.tracker.phase, seconds))
            assert table.tracker.legal_for_me()
    assert starts == [FIRST, HAND]
    for seat in (1, 2):
        assert seen_counts[seat] == {n for _, n in changes[seat]}
    assert [phase for phase, _ in turns] == [Phase.CALL, Phase.ROB, Phase.DOUBLE] + [Phase.PLAY]*8
    assert 21 <= turns[1][1] < 21.6
    t = table.tracker
    assert repairs == 10 and hidden.tracker.hist == t.hist
    assert t.phase == Phase.DONE and t.hand_sizes == [11, 0, 4]
    assert t.bid_log == [(1, 1), (2, 2), (0, 2)] and t.double_mult == [1, 1, 1]
    assert np.array_equal(t.bottom, parse_cards_text("744"))
    expected = "44 99 QQ AA 8888 p p KKK44 3333 5555 p p TTT77 p p Q A p X D p JJJJ p p 2".split()
    assert [(seat, a.counts) for a, seat in t.hist[6:]] == [
        ((i+1) % 3, tuple(parse_cards_text("" if cards == "p" else cards)))
        for i, cards in enumerate(expected)
    ]


@pytest.mark.skipif(not VIDEO_DEC30.is_file(), reason="local desktop recording not distributed")
def test_dec30_video_landlord_end_to_end():
    """1272x716 scaled recording starting at DOUBLE: 20-card landlord hand, 16-card badges, 0.8s straight."""
    reader = TableReader()
    table = VisionTable(fps=10)
    for cmd in ("start 0 DX222AKKQQT987553", "1", "0", "0"):
        table.command(cmd)
    turns = []
    for seconds, frame in video_frames(str(VIDEO_DEC30), 10):
        raw = reader.read(frame)
        table.observe(raw)
        assert not table.paused and not table.warning, (seconds, table.warning)
        if table.ready:
            turns.append((table.tracker.phase, seconds))
            assert table.tracker.legal_for_me()
    assert [phase for phase, _ in turns] == [Phase.DOUBLE] + [Phase.PLAY] * 12
    t = table.tracker
    assert t.phase == Phase.PLAY and t.hand_sizes == [8, 7, 3]
    assert np.array_equal(t.bottom, parse_cards_text("T95"))
    expected = (
        "7 T K A 2 p p 4443 888T p p 76543 p p 3 8 p J 2 p p 99 p QQ KK p p TT JJ p QQ AA p"
    ).split()
    assert [(seat, a.counts) for a, seat in t.hist[6:]] == [
        (i % 3, tuple(parse_cards_text("" if cards == "p" else cards)))
        for i, cards in enumerate(expected)
    ]


def test_threaded_stdin_commands_nonblocking(monkeypatch):
    import io
    import time
    from ddz.cli.vision import _StdinCommands

    monkeypatch.setattr("sys.stdin", io.StringIO("pause\ngo\nexit\n"))
    reader = _StdinCommands(True, force_thread=True)
    got = []
    deadline = time.monotonic() + 2.0
    while len(got) < 3 and time.monotonic() < deadline:
        line = reader.poll()
        if line is not None:
            got.append(line.strip())
        else:
            time.sleep(0.01)
    assert got == ["pause", "go", "exit"]
    assert reader.poll() is None


def simulate_deal(seed, drop_rate, table_type=VisionTable, *, clockless=True, hide_passes=False):
    """Feed a seeded legal game as public frames. No manual repair or private cards."""
    def compact(counts):
        return "".join(rank * int(n) for rank, n in zip("3456789TJQKA2XD", counts))[::-1]

    game = Env()
    first, = game.reset(seed, "classic_rob_v1")
    rng, noise = random.Random(seed), random.Random(1000000 + seed)
    hand = compact(game.hand_of(0))
    for kind in (ActionKind.CALL, ActionKind.NO_ROB, ActionKind.NO_ROB):
        s, = game.pending()
        game.step({s: next(a for a in game.legal(s) if a.kind == kind)})
    bottom = compact(game.public_bottom)
    game.step({s: next(a for a in game.legal(s) if a.kind == ActionKind.NO_DOUBLE)
               for s in game.pending()})
    table = table_type()
    for cmd in (f"start {first} {hand}", "1", "0", "0", bottom, "000"):
        table.command(cmd)
    expected, labels = [], [None]*3
    recovered = wrong = advised = false_stops = 0
    lost_cards, lost_passes = set(), set()

    def feed(clock, strong=False):
        nonlocal advised, recovered, wrong, false_stops
        frame = Reading(hand=compact(game.hand_of(0)) or None,
                        clock=None if clockless and clock != 0 else clock,
                        prompt=Phase.PLAY if clock == 0 else None, actions=tuple(labels),
                        hand_counts=tuple(game.hand_size(i) for i in range(3)),
                        strong_play=tuple(strong and i == actor for i in range(3)))
        start = len(table.tracker.hist) - 6
        table.observe(frame)
        # Count only correctly restored passes whose caption was absent or
        # visible for one frame, never a re-confirmed, fully visible label.
        for i, event in enumerate(table.tracker.hist[6+start:], start):
            recovered += int(i in lost_passes and event == expected[i])
        if table.ready:
            advised += 1
            wrong += int(table.tracker.hist[6:] != expected or clock != 0)
        if table.paused:
            false_stops += int(not any(i >= len(table.tracker.hist)-6 for i in lost_cards))

    actor = first
    feed(first)
    feed(first)
    while game.phase != Phase.DONE and not table.paused:
        actor, = game.pending()
        legal = game.legal(actor)
        # The screen cannot encode which declaration was chosen for an
        # ambiguous airplane. Draw only hands with a unique declaration.
        action = rng.choice(legal)
        if sum(a.counts == action.counts for a in legal) > 1:
            action = next(a for a in legal if sum(b.counts == a.counts for b in legal) == 1)
        game.step({actor: action})
        expected.append((action, actor))
        clock = None if game.phase == Phase.DONE else (actor + 1) % 3
        if clock is not None:
            labels[clock] = None
        text = compact(action.counts) or "p"
        miss, fast = noise.random() < drop_rate, noise.random() < .20 and drop_rate > 0
        miss |= hide_passes and text == "p"
        if (miss or fast) and text == "p":
            lost_passes.add(len(expected)-1)
        if miss and text != "p":
            lost_cards.add(len(expected)-1)
        labels[actor] = None if miss else text
        # Fast plays expose a single clear frame before the animation.
        for i in range(2 if fast else 4):
            if i and fast:
                labels[actor] = None
            feed(clock, strong=not miss and text != "p")
            if table.paused:
                break
    for _ in range(8):
        if table.paused or table.tracker.phase == Phase.DONE:
            break
        feed(None)
    wrong_history = int(table.tracker.hist[6:] != expected[:len(table.tracker.hist)-6])
    return (len(lost_passes), recovered, advised, wrong, wrong_history, false_stops, int(table.paused),
            int(table.tracker.phase == Phase.DONE and table.tracker.hist[6:] == expected))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 27, 34])
def test_seeded_legal_deal(seed):
    result = simulate_deal(seed, 0)
    assert result[3:] == (0, 0, 0, 0, 1)


@pytest.mark.parametrize("seed", [0, 12, 27, 50])
def test_entire_legal_deal_without_countdowns_or_pass_labels(seed):
    result = simulate_deal(seed, 0, hide_passes=True)
    assert result[0] == result[1] > 0 and result[3:] == (0, 0, 0, 0, 1)


@pytest.mark.parametrize("seed", [4, 7, 29, 54])
def test_fast_legal_deal_with_dropped_labels(seed):
    result = simulate_deal(seed, .03)
    assert result[3:6] == (0, 0, 0)
    assert result[6] + result[7] == 1
