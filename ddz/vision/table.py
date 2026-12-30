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
    """Trace contiguous bids backwards from the first confirmed turn."""
    seat = frame.turn
    if seat is None or frame.actions[seat] is not None:
        return None
    for _ in range(2):
        if frame.actions[(seat-1) % 3] not in BIDS:
            break
        seat = (seat-1) % 3
    if seat == frame.turn and any(a in BIDS for a in frame.actions):
        return None  # a bid is visible, but the intervening seat is missing
    if frame.actions[seat] in BIDS[2:]:
        return None  # missing caller
    if frame.prompt in (Phase.CALL, Phase.ROB) and (
            (frame.prompt == Phase.ROB) != ("叫地主" in frame.actions)):
        return None
    return seat


def _cards(text):
    if not 1 <= len(text) <= 20 or any(c not in RANKS + "XD" for c in text):
        raise ValueError("牌面请用 3–9、T、J、Q、K、A、2、X、D 表示")
    return parse_cards_text(text)


def _compact(counts):
    return "".join(c * int(n) for c, n in zip(RANKS + "XD", counts))[::-1]


class VisionTable:
    def __init__(self, fps=10):
        # Badges often update 200-300 ms before normal cards land, and up to
        # ~0.8-1.2 s before straight/bomb/plane animations settle. Allow the
        # longer window only while the current seat alone dropped cards and
        # no later player has moved yet.
        self.fps = fps
        self.grace = max(4, round(.55 * fps))
        self.anim_grace = max(12, round(1.5 * fps))
        self.tracker = PublicTableTracker()
        self.initial = None
        self.previous = None
        self.consumed = [None] * 3
        self.doubles = [None] * 3
        self.advised = False
        self.ready = False
        self.warning = ""
        self.paused = False
        self.repair = None
        self._clear_evidence()

    def _clear_evidence(self):
        self.ahead = 0
        self.pending = 0
        self.lag = 0
        self.loss = [None] * 3
        self.known = [False] * 3
        self.cleared = set()
        self.after = None
        self.crossed = set()
        self.manual = set()

    def start(self, hand, first):
        self.tracker.start_classic_deal(_cards(hand), first)
        self.initial = hand
        self.consumed = [None] * 3
        self.doubles = [None] * 3
        self.advised = False
        self.repair = None
        self._clear_evidence()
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

    def _resolve(self, text, declaration=None):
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
        return choices[index]

    def _play(self, text, declaration=None):
        t = self.tracker
        seat = t.current_seat
        action = self._resolve(text, declaration)
        done = t.apply_play(seat, action)
        self.consumed[seat] = _compact(action.counts) or "p"
        self.cleared.discard(seat)
        if seat == 0:
            self.after = None
        self.advised = False
        played = "不出" if text == "p" else text
        return f"{SEATS[seat]} {played}" + ("  本局结束" if done else "")

    def _stop(self, seat, reason, log):
        t = self.tracker
        self.paused = True
        self.repair = len(t.hist)
        self.ready = False
        self.warning = (f"已停录，{SEATS[seat]}{reason}。请按顺序补录，"
                        f"{self.waiting()}，完成后输入 go，或等待新局")
        log.append(self.warning)

    def _advance(self, frame, raw, prev, log):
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

        if t.phase == Phase.PLAY:
            self._sync_play(frame, raw, prev, log)

    def _sync_play(self, frame, raw, prev, log):
        t = self.tracker
        turn = frame.turn
        # The display may lag a valid manual command. Never issue a new
        # recommendation while the two sources disagree, in either direction.
        larger = next((s for s, c in enumerate(frame.hand_counts)
                       if c is not None and c > t.hand_sizes[s]), None)
        if larger is not None:
            self.lag += 1
            if larger not in self.manual and self.lag >= self.grace:
                self._stop(larger, "的余牌多于记录，请用 undo 核对前一手", log)
            return
        self.lag = 0
        # A manual entry can precede the animation or even the player's click.
        # Do not interpret the old prompt as a jump past the next two players.
        if self.manual:
            if turn in self.manual and turn != t.current_seat:
                return
            if turn is not None or all(frame.hand_counts[s] == t.hand_sizes[s]
                                       and frame.actions[s] == self.consumed[s] for s in self.manual):
                self.manual.clear()
        seat = t.current_seat
        if turn is not None:
            distance = (turn - seat) % 3
            if distance < self.ahead:
                self._stop(seat, "的操作缺失，轮次已绕回", log)
                return
            self.ahead = distance
        elif self.ahead and prev.turn is None and raw.turn is None:
            # A confirmed later turn has now disappeared. Only a loss
            # already seen before that boundary can still get a late label.
            for i in range(self.ahead):
                s = (seat + i) % 3
                if self.loss[s] is None:
                    self.crossed.add(s)
        self._check_counts(frame, raw, prev, log)
        if self.paused:
            return
        for _ in range(3):
            seat = t.current_seat
            if turn == seat and seat in self.cleared:
                self.consumed[seat] = None
            text = None if raw.turn == seat else self._candidate(seat, frame, raw, prev)
            inferred = False
            if not text:
                if not self._can_skip(seat, frame, raw, prev):
                    break
                if not (turn is not None and self.ahead) and not self._successor(frame, raw, prev):
                    break
                text, inferred = "p", True
            try:
                message = self._play(text)
            except ValueError as exc:
                self.warning = str(exc)
                break
            log.append(message + ("（余牌未变，自动补录）"
                                  if inferred and frame.actions[seat] != "p" else ""))
            self.loss[seat] = None
            self.crossed.discard(seat)
            self.manual.clear()
            self.ahead = max(0, self.ahead - 1)
            self.pending = 0
            if t.phase == Phase.DONE:
                return

        self.after = frame.hand if self.loss[0] is not None else None
        self._check_gaps(frame, log)

    def _check_counts(self, frame, raw, prev, log):
        t = self.tracker
        for s, count in enumerate(frame.hand_counts):
            if count is not None:
                self.known[s] = True
            # A previous lead can clear while we are still waiting for a
            # missing pass. Track this separately for every seat. A flash
            # that hides and restores the same cards cancels the transition.
            if count == t.hand_sizes[s] and self.consumed[s] is not None:
                if prev.actions[s] is None and raw.actions[s] is None:
                    self.cleared.add(s)
                elif raw.actions[s] == self.consumed[s]:
                    self.cleared.discard(s)
            if count is not None and count < t.hand_sizes[s]:
                if s in self.crossed:
                    self._stop(s, "上轮操作未确认，余牌又发生变化", log)
                    return
                if self.loss[s] is not None and count != self.loss[s]:
                    self._stop(s, "余牌再次变化，前一手未确认", log)
                    return
                self.loss[s] = count
            elif (self.loss[s] is not None and count == t.hand_sizes[s] and not self.ahead
                  and frame.turn in (s, None) and not self.crossed
                  and all(self.loss[i] is None for i in range(3) if i != s)):
                # An isolated bad reading followed by the original number
                # before the turn advances is not a persistent loss.
                self.loss[s] = None

    def _check_gaps(self, frame, log):
        t = self.tracker
        # Seal gaps in front of a later player's activity, even when the
        # skipped badge was obscured. A later loss cannot fill an earlier gap.
        seat = t.current_seat
        for offset in (1, 2):
            later = (seat + offset) % 3
            if self.loss[later] is not None or self._fresh_pass(later, frame):
                for i in range(offset):
                    skipped = (seat + i) % 3
                    if self.loss[skipped] is None:
                        self.crossed.add(skipped)
        if self.ahead or self.crossed or any(n is not None for n in self.loss):
            self.pending += 1
            other_loss = any(self.loss[i] is not None for i in range(3) if i != seat)
            anim_only = (not self.ahead and not self.crossed and not other_loss
                         and self.loss[seat] is not None and self.loss[seat] > 0)
            limit = self.anim_grace if anim_only else self.grace
            if self.pending >= limit:
                lost = next((s for s in (seat, (seat+1) % 3, (seat+2) % 3)
                             if self.loss[s] is not None), None)
                if lost is not None:
                    self._stop(lost, f"余牌从 {t.hand_sizes[lost]} 降至 {self.loss[lost]}，缺少牌面", log)
                else:
                    self._stop(seat, "的操作缺失，轮次已前进", log)
        else:
            self.pending = 0

    def _fresh_pass(self, seat, frame):
        return (frame.actions[seat] == "p" and self.consumed[seat] != "p"
                and frame.hand_counts[seat] == self.tracker.hand_sizes[seat])

    def _can_skip(self, seat, frame, raw, prev):
        t = self.tracker
        if seat == 0 and (raw.hand or prev.hand):
            if not frame.hand or not np.array_equal(_cards(frame.hand), t.my_hand):
                return False
        return (t.table_owner >= 0 and self.loss[seat] is None
                and frame.hand_counts[seat] == t.hand_sizes[seat]
                and all(f.actions[seat] in (None, "p") for f in (prev, raw)))

    def _successor(self, frame, raw, prev):
        """Validate up to two missing passes and their witness as a unit.

        Trial passes change the legal plays (two passes reset the table).
        Always undo them, including when a declaration is ambiguous.
        """
        t = self.tracker
        if not any(self.loss[s] is not None or self._fresh_pass(s, frame)
                   for s in range(3) if s != t.current_seat):
            return False
        start = len(t.hist)
        try:
            for _ in range(2):
                t.apply_play(t.current_seat, self._resolve("p"))
                seat = t.current_seat
                if seat == raw.turn:
                    return False
                text = self._candidate(seat, frame, raw, prev)
                if text:
                    n = 0 if text == "p" else len(text)
                    if frame.hand_counts[seat] != t.hand_sizes[seat] - n:
                        return False
                    self._resolve(text)
                    return True
                if not self._can_skip(seat, frame, raw, prev):
                    return False
        except ValueError:
            return False
        finally:
            while len(t.hist) > start:
                t.undo()
        return False

    def _candidate(self, seat, frame, raw, prev):
        t = self.tracker
        text = frame.actions[seat]
        if text in BIDS + DOUBLES:
            return None
        count = frame.hand_counts[seat]
        loss = self.loss[seat]
        size = t.hand_sizes[seat]
        if seat == 0 and frame.hand:
            after = _cards(frame.hand)
            if (not text and (frame.turn == 1 or (self.advised and frame.hand == self.after))
                    and (after <= t.my_hand).all()):
                text = _compact(t.my_hand - after)
            if text and text != "p" and not np.array_equal(after + _cards(text), t.my_hand):
                return None
            if text == "p" and not np.array_equal(after, t.my_hand):
                return None
        elif seat == 0 and count == 0 and not text:
            text = _compact(t.my_hand)
        elif not text and count is not None and count == loss:
            # An isolated clear observation can bridge a flash, but only with
            # an independent, two-frame count drop of exactly that size.
            candidates = {f.actions[seat] for f in (prev, raw)
                          if f.strong_play[seat] and f.actions[seat]
                          and len(f.actions[seat]) == size-count}
            if len(candidates) == 1:
                text = candidates.pop()
        if text and text != "p":
            # A cut-off combination can itself be a legal play. Require the
            # full loss, including any confirmed before the animation.
            if loss is not None and len(text) != size - loss:
                return None
            if seat in self.crossed or (self.known[seat] and raw.count(seat) is None):
                return None
            if raw.count(seat) is not None and raw.count(seat) != size - len(text):
                return None
            if (self.consumed[seat] != _compact(_cards(text))
                    or (seat in self.cleared and loss is not None)):
                return text
        if loss is not None or t.table_owner < 0 or raw.count(seat) not in (None, size):
            return None
        if text == "p" and self.consumed[seat] != "p":
            return "p"
        return None

    def observe(self, raw: Reading | None) -> list[str]:
        self.ready = False
        self.warning = ""
        prev, self.previous = self.previous, raw
        if self.paused and self.repair is None:
            return []
        if not prev or not raw:
            if not self.paused and self.pending:
                self.pending += 1
                if self.pending >= self.grace:
                    log = []
                    self._stop(self.tracker.current_seat, "的操作未确认，画面中断", log)
                    return log
            return []
        frame = Reading(_stable(raw.hand, prev.hand), _stable(raw.bottom, prev.bottom),
                        raw.covered and prev.covered, _stable(raw.prompt, prev.prompt),
                        _stable(raw.clock, prev.clock),
                        tuple(_stable(a, b) for a, b in zip(raw.actions, prev.actions)),
                        tuple(_stable(raw.count(s), prev.count(s)) for s in range(3)))
        log = []
        t = self.tracker
        try:
            if frame.covered and frame.hand and len(frame.hand) == 17:
                first = _first_caller(frame)
                new_hand = self.initial and _compact(_cards(self.initial)) != _compact(_cards(frame.hand))
                if first is not None and (self.repair is not None or not self.initial or t.phase == Phase.DONE or
                                          (new_hand and (t.phase == Phase.PLAY or not any(frame.actions)))):
                    self.paused = False
                    log.append(self.start(frame.hand, first))
            if self.paused:
                return log
            if not self.initial:
                if frame.prompt is not None:
                    self.warning = "未读到完整开局，等待下一局或输入 start 首叫座位 17张手牌"
                return log
            self._advance(frame, raw, prev, log)
            if self.paused or self.pending or self.lag or self.manual:
                return log
            if frame.prompt is not None and t.phase != Phase.DONE:
                if t.phase != frame.prompt or (t.phase != Phase.DOUBLE and t.current_seat != 0):
                    self.warning = "画面已轮到你，缺少前面的操作"
                elif t.phase == Phase.DOUBLE and not t.bottom_revealed:
                    self.warning = "未读到底牌"
                elif self.advised:
                    return log
                elif t.phase == Phase.PLAY and any(
                        self.known[s] and raw.count(s) != t.hand_sizes[s] for s in (1, 2)):
                    return log  # wait for the badge before advising on a changing frame
                elif not frame.hand or not np.array_equal(_cards(frame.hand), t.my_hand):
                    self.warning = "手牌未读全或与记录不符"
                else:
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
            self.__init__(self.fps)
            return self.waiting()
        if cmd in ("pause", "go"):
            if cmd == "go" and self.repair is not None:
                if len(t.hist) <= self.repair and t.phase != Phase.DONE:
                    raise ValueError("缺失操作尚未补录  " + self.waiting())
                self.manual.clear()
                self.repair = None
            self.paused = cmd == "pause"
            self.previous = None
            return ("已暂停识别，输入 go 继续  " if self.paused else "已恢复识别  ") + self.waiting()
        if cmd.startswith("start "):
            _, seat, cards = cmd.split()
            return self.start(cards.upper().replace("10", "T").replace("0", "T"), int(seat))
        if cmd == "undo":
            if not t.undo():
                raise ValueError("没有可撤回的操作")
            if self.repair is not None:
                self.repair = len(t.hist)
            self.paused = True
            self._clear_evidence()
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
        seat = t.current_seat
        if self.repair is not None and self.loss[seat] is not None:
            missing = t.hand_sizes[seat] - self.loss[seat]
            if text == "p" or len(cards) != missing:
                raise ValueError(f"{SEATS[seat]}的余牌已减少 {missing} 张，请核实牌面")
        message = self._play("p" if text == "p" else cards, index or None)
        self.manual.add(seat)
        self.loss[seat] = None
        self.crossed.discard(seat)
        self.pending = self.ahead = 0
        self.previous = None
        return message
