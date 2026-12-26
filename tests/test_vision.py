"""Screen recognition and event synchronization. Only the last test needs a private MP4."""
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from ddz.env.rules import parse_cards_text
from ddz.env.types import ActionKind, Phase
from ddz.vision.reader import BIDS, DOUBLES, RANKS, Reading, TableReader
from ddz.vision.source import parse_region, video_frames
from ddz.vision.table import VisionTable


HAND = "22AKQQ99776663333"
FIRST = "DX2KKQJJJT9764433"
VIDEO = Path(__file__).resolve().parents[1] / "cv" / "12月26日 (1).mp4"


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


@pytest.mark.skipif(not VIDEO.is_file(), reason="local desktop recording not distributed")
def test_dec26_video_end_to_end():
    reader = TableReader()
    table = VisionTable()
    turns, starts = [], []
    for seconds, frame in video_frames(str(VIDEO), 10):
        old = table.initial
        table.observe(reader.read(frame))
        if table.initial and old != table.initial:
            starts.append(table.initial)
        if table.ready:
            turns.append((table.tracker.phase, seconds))
            assert table.tracker.legal_for_me()
    assert starts == [FIRST, HAND]
    assert [phase for phase, _ in turns] == [Phase.CALL, Phase.ROB, Phase.DOUBLE] + [Phase.PLAY]*8
    assert 21 <= turns[1][1] < 21.6
    t = table.tracker
    assert t.phase == Phase.DONE and t.hand_sizes == [11, 0, 4]
    assert t.bid_log == [(1, 1), (2, 2), (0, 2)] and t.double_mult == [1, 1, 1]
    assert np.array_equal(t.bottom, parse_cards_text("744"))
    expected = "44 99 QQ AA 8888 p p KKK44 3333 5555 p p TTT77 p p Q A p X D p JJJJ p p 2".split()
    assert [(seat, a.counts) for a, seat in t.hist[6:]] == [
        ((i+1) % 3, tuple(parse_cards_text("" if cards == "p" else cards)))
        for i, cards in enumerate(expected)
    ]
