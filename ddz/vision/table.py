"""Turn stable screen observations into validated public events, never into clicks."""
from __future__ import annotations

import numpy as np

from ddz.env.public_tracker import PublicTableTracker
from ddz.env.rules import parse_cards_text
from ddz.env.types import Phase
from ddz.vision.reader import BIDS, DOUBLES, RANKS, Reading

SEATS = ("你", "下家", "上家")
STAGES = ("叫地主", "抢地主", "加倍", "出牌", "结束")


def _stable(a, b):
    return a if a == b else None


def _first_caller(frame: Reading):
    """A continuous run of visible bids ends at the current clock."""
    seat = frame.clock
    if seat is None or frame.actions[seat] is not None:
        return None
    for _ in range(2):
        if frame.actions[(seat-1) % 3] not in BIDS:
            break
        seat = (seat-1) % 3
    if frame.actions[seat] in BIDS[2:]:
        return None  # missing caller
    if frame.prompt == Phase.ROB and "叫地主" not in frame.actions:
        return None
    return seat


def _cards(text):
    if not 1 <= len(text) <= 20 or any(c not in RANKS + "XD" for c in text):
        raise ValueError("牌面请用 3–9、T、J、Q、K、A、2、X、D 表示")
    return parse_cards_text(text)


def _compact(counts):
    return "".join(c * int(n) for c, n in zip(RANKS + "XD", counts))[::-1]


class VisionTable:
    def __init__(self):
        self.tracker = PublicTableTracker()
        self.initial = None
        self.previous = None
        self.consumed = [None] * 3
        self.doubles = [None] * 3
        self.advised = False
        self.ready = False
        self.warning = ""
        self.paused = False

    def start(self, hand, first):
        self.tracker.start_classic_deal(_cards(hand), first)
        self.initial = hand
        self.consumed = [None] * 3
        self.doubles = [None] * 3
        self.advised = False
        return f"新局  手牌 {hand}  首叫 {SEATS[first]}"

    def _bid(self, text):
        t = self.tracker
        seat = t.current_seat
        status = t.apply_auction(seat, text in ("叫地主", "抢地主"))
        self.advised = False
        message = f"{SEATS[seat]} {text}"
        if status == "redeal":
            self.initial = None
            message += "  三家不叫，等待重发"
        elif status == "need_bottom":
            message += f"  地主是{SEATS[t.landlord]}"
        return message

    def _play(self, text, declaration=None):
        t = self.tracker
        seat = t.current_seat
        counts = np.zeros(15, np.uint8) if text == "p" else _cards(text)
        if seat == 0:
            choices = [a for a in t.legal_for_me() if a.counts == tuple(counts)]
        else:
            choices = t.match_opponent_play(seat, counts)
        if not choices:
            raise ValueError(f"{SEATS[seat]}的 {text} 与桌面或剩余牌冲突")
        if len(choices) > 1 and declaration is None:
            options = " / ".join(f"{text}:{i} {a}" for i, a in enumerate(choices))
            raise ValueError(f"牌型不唯一，请选择 {options}")
        index = 0 if declaration is None else int(declaration)
        if not 0 <= index < len(choices):
            raise ValueError("牌型编号超出范围")
        done = t.apply_play(seat, choices[index])
        self.consumed[seat] = _compact(counts) or "p"
        self.advised = False
        played = "不出" if text == "p" else text
        return f"{SEATS[seat]} {played}" + ("  本局结束" if done else "")

    def _advance(self, frame, log):
        t = self.tracker
        # Both opponents may have acted between two samples. Apply each visible
        # seat at most once, always in rule order, stopping at the first gap.
        while self.initial and t.phase in (Phase.CALL, Phase.ROB):
            text = frame.actions[t.current_seat]
            offset = 0 if t.phase == Phase.CALL else 2
            if text not in BIDS[offset:offset+2]:
                break
            log.append(self._bid(text))

        if t.phase == Phase.DOUBLE:
            if not t.bottom_revealed and frame.bottom:
                t.reveal_bottom(_cards(frame.bottom))
                log.append(f"底牌 {frame.bottom}")
            for seat, text in enumerate(frame.actions):
                if text in DOUBLES:
                    self.doubles[seat] = text == "加倍"
            if t.bottom_revealed and None not in self.doubles:
                t.apply_doubles(tuple(self.doubles))
                self.advised = False
                log.append("加倍（你/下家/上家） " + "".join(str(int(x)) for x in self.doubles))

        if t.phase != Phase.PLAY:
            return
        for _ in range(3):
            seat = t.current_seat
            text = frame.actions[seat]
            if seat == frame.clock:
                self.consumed[seat] = None
                break
            if text in BIDS + DOUBLES:
                break
            if seat == 0 and frame.hand:
                # A stable hand loss AND the next player's clock can recover
                # a play hidden by an animation. Never infer a pass from silence.
                after = _cards(frame.hand)
                if not text and frame.clock == 1 and (after <= t.my_hand).all():
                    text = _compact(t.my_hand - after)
                if text and text != "p" and not np.array_equal(after + _cards(text), t.my_hand):
                    break
                if text == "p" and not np.array_equal(after, t.my_hand):
                    break
            if not text:
                break
            key = "p" if text == "p" else _compact(_cards(text))
            if key == self.consumed[seat]:
                break
            log.append(self._play(text))
            if t.phase == Phase.DONE:
                break

    def observe(self, raw: Reading | None) -> list[str]:
        self.ready = False
        self.warning = ""
        prev, self.previous = self.previous, raw
        if self.paused or not prev or not raw:
            return []
        frame = Reading(_stable(raw.hand, prev.hand), _stable(raw.bottom, prev.bottom),
                        raw.covered and prev.covered, _stable(raw.prompt, prev.prompt),
                        _stable(raw.clock, prev.clock),
                        tuple(_stable(a, b) for a, b in zip(raw.actions, prev.actions)))
        log = []
        t = self.tracker
        try:
            if frame.covered and frame.hand and len(frame.hand) == 17:
                first = _first_caller(frame)
                new_hand = self.initial and _compact(_cards(self.initial)) != _compact(_cards(frame.hand))
                if first is not None and (not self.initial or t.phase == Phase.DONE or
                                          (new_hand and not any(frame.actions))):
                    log.append(self.start(frame.hand, first))
            if not self.initial:
                if frame.prompt is not None:
                    self.warning = "未读到完整开局，等待下一局或输入 start 首叫座位 17张手牌"
                return log
            self._advance(frame, log)
            if frame.prompt is not None and t.phase != Phase.DONE:
                if t.phase != frame.prompt or (t.phase != Phase.DOUBLE and t.current_seat != 0):
                    self.warning = "画面已轮到你，缺少前面的操作"
                elif t.phase == Phase.DOUBLE and not t.bottom_revealed:
                    self.warning = "未读到底牌"
                elif not frame.hand or not np.array_equal(_cards(frame.hand), t.my_hand):
                    self.warning = "手牌未读全或与记录不符"
                elif not self.advised:
                    self.ready = self.advised = True
        except ValueError as exc:
            self.warning = str(exc)
        return log

    def waiting(self):
        t = self.tracker
        if not self.initial or t.phase == Phase.DONE:
            return "等待新局"
        if t.phase == Phase.DOUBLE:
            return "输入三张底牌" if not t.bottom_revealed else "输入三家加倍，如 000"
        if t.phase == Phase.PLAY:
            return f"等待{SEATS[t.current_seat]}出牌（牌面或 p）"
        return f"等待{SEATS[t.current_seat]}{STAGES[t.phase]}（1/0）"

    def command(self, line):
        """Manual repairs use the same validations as observed events."""
        t = self.tracker
        cmd = line.strip().lower()
        if cmd == "reset":
            self.__init__()
            return self.waiting()
        if cmd in ("pause", "go"):
            self.paused = cmd == "pause"
            self.previous = None
            return ("已暂停识别，输入 go 继续  " if self.paused else "已恢复识别  ") + self.waiting()
        if cmd.startswith("start "):
            _, seat, cards = cmd.split()
            return self.start(cards.upper().replace("10", "T").replace("0", "T"), int(seat))
        if cmd == "undo":
            if not t.undo():
                raise ValueError("没有可撤回的操作")
            self.paused = True
            self.advised = False
            self.doubles = [None] * 3
            self.consumed = [None] * 3
            if t.phase == Phase.PLAY:
                for action, seat in t.hist[len(t.bid_log)+3:]:
                    self.consumed[seat] = _compact(action.counts) or "p"
            if self.initial is None:
                self.initial = _compact(t.my_hand)
            return "已撤回并暂停，修正后输入 go 继续  " + self.waiting()
        if not self.initial or t.phase == Phase.DONE:
            raise ValueError("请先输入 start 首叫座位 17张手牌")
        if t.phase in (Phase.CALL, Phase.ROB):
            if cmd not in ("1", "0", "y", "n"):
                raise ValueError(self.waiting())
            return self._bid(BIDS[2*int(t.phase) + int(cmd in ("1", "y"))])
        if t.phase == Phase.DOUBLE and t.bottom_revealed:
            if len(cmd) != 3 or set(cmd) - {"0", "1"}:
                raise ValueError(self.waiting())
            t.apply_doubles(tuple(c == "1" for c in cmd))
            self.advised = False
            return "加倍 " + cmd
        text, _, index = cmd.partition(":")
        cards = text.upper().replace("10", "T").replace("0", "T")
        if t.phase == Phase.DOUBLE:
            t.reveal_bottom(_cards(cards))
            return "底牌 " + cards
        return self._play("p" if text == "p" else cards, index or None)
