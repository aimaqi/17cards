from __future__ import annotations

import copy
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ddz import _ddz_cpp
from ddz.env.rules import DECK_COUNTS, load_rule_spec
from ddz.env.types import (
    ACTION_REC_BYTES,
    Action,
    ActionKind,
    DoubleState,
    HIST_EVENT_BYTES,
    NUM_RANKS,
    PUBLIC_BYTES,
    Phase,
    PolicyView,
)


class PublicTableTracker:
    """Tracks an online match using ONLY Seat 0's own hand and public table events.

    Produces a PolicyView byte-for-byte identical to C++ Env.observe(0), enabling
    live online advising without knowing opponents' hidden hands.
    """

    def __init__(self, rule_id: str = "classic_rob_v1") -> None:
        self.rule_spec = load_rule_spec(rule_id)
        self.rule_id = self.rule_spec.rule_id
        self._deck = np.asarray(DECK_COUNTS, dtype=np.uint8)
        self._history_stack: List[dict] = []
        self.reset_empty()

    def reset_empty(self) -> None:
        self.phase: Phase = Phase.CALL if self.rule_spec.has_auction else Phase.PLAY
        self.my_hand = np.zeros(NUM_RANKS, dtype=np.uint8)
        self.played = [np.zeros(NUM_RANKS, dtype=np.uint8) for _ in range(3)]
        self.hand_sizes = [17, 17, 17]
        self.play_turns = [0, 0, 0]
        self.bottom = np.zeros(NUM_RANKS, dtype=np.uint8)
        self.bottom_revealed = False

        self.first_caller: int = -1
        self.caller: int = -1
        self.temp_landlord: int = -1
        self.landlord: int = -1
        self.current_seat: int = -1

        self.robs: int = 0
        self.call_asked: int = 0
        self.declined_call = [False, False, False]
        self.rob_queue: List[int] = []
        self.rob_pos: int = 0
        self.in_rerob: bool = False
        self.anyone_robbed: bool = False
        self.bid_log: List[Tuple[int, int]] = []  # (seat, code 0..3)

        self.double_states = [
            DoubleState.UNKNOWN if self.rule_spec.has_double else DoubleState.NO
            for _ in range(3)
        ]
        self.double_mult = [1, 1, 1]

        self.table_owner: int = -1
        self.table_action: Action = Action.simple(ActionKind.PASS)
        self.pass_count: int = 0
        self.bombs: int = 0
        self.rockets: int = 0
        self.redeal_count: int = 0
        self.hist: List[Tuple[Action, int]] = []
        self._history_stack.clear()

    def _snapshot(self) -> dict:
        return {
            "phase": self.phase,
            "my_hand": self.my_hand.copy(),
            "played": [p.copy() for p in self.played],
            "hand_sizes": list(self.hand_sizes),
            "play_turns": list(self.play_turns),
            "bottom": self.bottom.copy(),
            "bottom_revealed": self.bottom_revealed,
            "first_caller": self.first_caller,
            "caller": self.caller,
            "temp_landlord": self.temp_landlord,
            "landlord": self.landlord,
            "current_seat": self.current_seat,
            "robs": self.robs,
            "call_asked": self.call_asked,
            "declined_call": list(self.declined_call),
            "rob_queue": list(self.rob_queue),
            "rob_pos": self.rob_pos,
            "in_rerob": self.in_rerob,
            "anyone_robbed": self.anyone_robbed,
            "bid_log": list(self.bid_log),
            "double_states": list(self.double_states),
            "double_mult": list(self.double_mult),
            "table_owner": self.table_owner,
            "table_action": self.table_action,
            "pass_count": self.pass_count,
            "bombs": self.bombs,
            "rockets": self.rockets,
            "redeal_count": self.redeal_count,
            "hist": list(self.hist),
        }

    def push_undo(self) -> None:
        self._history_stack.append(self._snapshot())

    def undo(self) -> bool:
        if not self._history_stack:
            return False
        st = self._history_stack.pop()
        for k, v in st.items():
            setattr(self, k, v)
        return True

    def start_classic_deal(self, my_hand: np.ndarray, first_caller: int) -> None:
        """Start a classic_rob_v1 deal with seat 0's 17 cards and first_caller in {0, 1, 2}."""
        h = np.asarray(my_hand, dtype=np.uint8)
        if h.shape != (NUM_RANKS,) or int(h.sum()) != 17 or (h > self._deck).any():
            raise ValueError("你的起始手牌必须是合法的 17 张牌")
        if first_caller not in (0, 1, 2):
            raise ValueError("首叫座位必须是 0(你) / 1(下家) / 2(上家)")
        self.reset_empty()
        self.my_hand = h.copy()
        self.first_caller = int(first_caller)
        self.current_seat = int(first_caller)
        self.phase = Phase.CALL

    def start_fixed_deal(self, my_hand_17: np.ndarray, bottom_3: np.ndarray, landlord: int) -> None:
        """Start a dz_fixed_v1 deal with seat 0's initial 17 cards, 3 bottom cards, and landlord."""
        h = np.asarray(my_hand_17, dtype=np.uint8)
        b = np.asarray(bottom_3, dtype=np.uint8)
        if h.shape != (NUM_RANKS,) or int(h.sum()) != 17:
            raise ValueError("起始手牌必须是 17 张")
        if b.shape != (NUM_RANKS,) or int(b.sum()) != 3:
            raise ValueError("底牌必须是 3 张")
        if ((h + b) > self._deck).any():
            raise ValueError("手牌加底牌超出 54 张标准牌堆上限")
        if landlord not in (0, 1, 2):
            raise ValueError("地主座号必须是 0 / 1 / 2")
        self.reset_empty()
        self.my_hand = (h + b) if landlord == 0 else h.copy()
        self.bottom = b.copy()
        self.bottom_revealed = True
        self.landlord = int(landlord)
        self.hand_sizes = [20 if s == landlord else 17 for s in range(3)]
        self.double_states = [DoubleState.NO, DoubleState.NO, DoubleState.NO]
        self.double_mult = [1, 1, 1]
        self.phase = Phase.PLAY
        self.current_seat = int(landlord)

    def unknown_pool(self) -> np.ndarray:
        """Cards not in seat 0's current hand and not yet played by anyone."""
        u = self._deck.astype(np.int16) - self.my_hand.astype(np.int16)
        for s in range(3):
            u -= self.played[s].astype(np.int16)
        if (u < 0).any():
            raise ValueError("牌数计数异常：出现负未知牌数（请检查录牌是否有误）")
        return u.astype(np.uint8)

    def legal_for_me(self) -> Tuple[Action, ...]:
        if self.phase == Phase.DONE:
            return ()
        if self.phase == Phase.DOUBLE:
            return (Action.simple(ActionKind.NO_DOUBLE), Action.simple(ActionKind.DOUBLE))
        if self.current_seat != 0:
            return ()
        if self.phase == Phase.CALL:
            return (Action.simple(ActionKind.NO_CALL), Action.simple(ActionKind.CALL))
        if self.phase == Phase.ROB:
            return (Action.simple(ActionKind.NO_ROB), Action.simple(ActionKind.ROB))
        tbl_empty = self.table_owner < 0
        mat = _ddz_cpp.generate_legal_play_moves(
            self.my_hand, self.table_action.raw, tbl_empty, self.rule_id
        )
        return tuple(Action.from_bytes(mat[i].tobytes()) for i in range(mat.shape[0]))

    def match_opponent_play(self, seat: int, counts: np.ndarray) -> List[Action]:
        """Find all legal declarations matching an opponent's played card counts."""
        if self.phase != Phase.PLAY or seat != self.current_seat or seat == 0:
            raise ValueError("当前未轮到该对手出牌")
        c = np.asarray(counts, dtype=np.uint8)
        n = int(c.sum())
        if n == 0:
            if self.table_owner < 0:
                return []
            return [Action.simple(ActionKind.PASS)]
        if n > self.hand_sizes[seat]:
            return []
        unk = self.unknown_pool()
        if (c > unk).any():
            return []
        # Generate all legal moves using ONLY `c` as the available hand, then filter exact counts == c
        tbl_empty = self.table_owner < 0
        mat = _ddz_cpp.generate_legal_play_moves(c, self.table_action.raw, tbl_empty, self.rule_id)
        want = tuple(int(x) for x in c.tolist())
        out = []
        for i in range(mat.shape[0]):
            a = Action.from_bytes(mat[i].tobytes())
            if a.counts == want:
                out.append(a)
        return out

    def apply_auction(self, seat: int, is_yes: bool) -> str:
        """Apply CALL/NO_CALL or ROB/NO_ROB for `seat`. Returns status: 'continue', 'redeal', or 'need_bottom'."""
        if self.phase not in (Phase.CALL, Phase.ROB) or seat != self.current_seat:
            raise ValueError("当前不处于该座位的叫/抢阶段")
        self.push_undo()

        if self.phase == Phase.CALL:
            act = Action.simple(ActionKind.CALL if is_yes else ActionKind.NO_CALL)
            self.hist.append((act, seat))
            if len(self.bid_log) < 4:
                self.bid_log.append((seat, 1 if is_yes else 0))
            self.call_asked += 1
            if not is_yes:
                self.declined_call[seat] = True
                if self.call_asked == 3:
                    self.redeal_count += 1
                    return "redeal"
                self.current_seat = (seat + 1) % 3
                return "continue"
            self.caller = seat
            self.temp_landlord = seat
            self.rob_queue = [
                (seat + step) % 3 for step in (1, 2) if not self.declined_call[(seat + step) % 3]
            ]
            self.rob_pos = 0
            if not self.rob_queue:
                self.landlord = seat
                self.temp_landlord = -1
                self.current_seat = -1
                self.phase = Phase.DOUBLE
                return "need_bottom"
            self.phase = Phase.ROB
            self.current_seat = self.rob_queue[0]
            return "continue"

        # PHASE_ROB
        act = Action.simple(ActionKind.ROB if is_yes else ActionKind.NO_ROB)
        self.hist.append((act, seat))
        if len(self.bid_log) < 4:
            self.bid_log.append((seat, 3 if is_yes else 2))
        if is_yes:
            self.temp_landlord = seat
            self.robs += 1
            if not self.in_rerob:
                self.anyone_robbed = True
        if self.in_rerob:
            self.landlord = self.temp_landlord
            self.temp_landlord = -1
            self.current_seat = -1
            self.phase = Phase.DOUBLE
            return "need_bottom"
        self.rob_pos += 1
        if self.rob_pos < len(self.rob_queue):
            self.current_seat = self.rob_queue[self.rob_pos]
            return "continue"
        if self.anyone_robbed:
            self.in_rerob = True
            self.current_seat = self.caller
            return "continue"
        self.landlord = self.caller
        self.temp_landlord = -1
        self.current_seat = -1
        self.phase = Phase.DOUBLE
        return "need_bottom"

    def reveal_bottom(self, bottom_3: np.ndarray) -> None:
        """Record the 3 publicly revealed bottom cards right after landlord is decided."""
        if self.phase != Phase.DOUBLE or self.bottom_revealed:
            raise ValueError("当前不在亮底阶段")
        b = np.asarray(bottom_3, dtype=np.uint8)
        if b.shape != (NUM_RANKS,) or int(b.sum()) != 3:
            raise ValueError("底牌必须是 3 张牌")
        unk = self.unknown_pool()
        if (b > unk).any():
            raise ValueError("底牌与你的手牌冲突（超出 54 张牌堆），请核对输入")
        self.push_undo()
        self.bottom = b.copy()
        self.bottom_revealed = True
        if self.landlord == 0:
            self.my_hand = (self.my_hand + b).astype(np.uint8)
        self.hand_sizes[self.landlord] += 3

    def apply_doubles(self, doubled: Tuple[bool, bool, bool]) -> None:
        """Apply all 3 simultaneously revealed double decisions (seat 0, 1, 2)."""
        if self.phase != Phase.DOUBLE or not self.bottom_revealed:
            raise ValueError("请先录入 3 张公开底牌再提交加倍结果")
        self.push_undo()
        acts = [Action.simple(ActionKind.DOUBLE if d else ActionKind.NO_DOUBLE) for d in doubled]
        for s in range(3):
            self.double_states[s] = DoubleState.YES if doubled[s] else DoubleState.NO
            self.double_mult[s] = 2 if doubled[s] else 1
        # Fixed landlord-relative reveal order (SPEC Section 2)
        for off in range(3):
            s = (self.landlord + off) % 3
            self.hist.append((acts[s], s))
        self.phase = Phase.PLAY
        self.current_seat = self.landlord

    def apply_play(self, seat: int, action: Action) -> bool:
        """Apply a validated play action for `seat`. Returns True iff game ended."""
        if self.phase != Phase.PLAY or seat != self.current_seat:
            raise ValueError("当前未轮到该座位出牌")
        self.push_undo()
        self.hist.append((action, seat))

        if action.kind == ActionKind.PASS:
            self.pass_count += 1
            if self.pass_count == 2:
                self.table_owner = -1
                self.table_action = Action.simple(ActionKind.PASS)
                self.pass_count = 0
            self.current_seat = (seat + 1) % 3
            return False

        cnt = np.asarray(action.counts, dtype=np.uint8)
        if seat == 0:
            if (cnt > self.my_hand).any():
                self.undo()
                raise ValueError("你没有这些牌")
            self.my_hand = (self.my_hand - cnt).astype(np.uint8)
        self.played[seat] = (self.played[seat] + cnt).astype(np.uint8)
        self.hand_sizes[seat] -= int(action.n)
        self.play_turns[seat] += 1
        if action.kind == ActionKind.BOMB:
            self.bombs += 1
        elif action.kind == ActionKind.ROCKET:
            self.rockets += 1

        self.table_owner = seat
        self.table_action = action
        self.pass_count = 0

        if self.hand_sizes[seat] == 0:
            self.phase = Phase.DONE
            self.current_seat = -1
            return True

        self.current_seat = (seat + 1) % 3
        return False

    def _rob_eligible_mask(self) -> int:
        if self.phase != Phase.ROB:
            return 0
        mask = 0
        if self.in_rerob:
            if 0 <= self.caller < 3:
                mask |= 1 << self.caller
            return mask
        for i in range(self.rob_pos, len(self.rob_queue)):
            mask |= 1 << self.rob_queue[i]
        if 0 <= self.caller < 3 and (self.anyone_robbed or self.rob_pos < len(self.rob_queue)):
            mask |= 1 << self.caller
        return mask

    def build_policy_view(self, full_history: bool = True, hist_cap: int = 16) -> PolicyView:
        """Build Seat 0's PolicyView, strictly byte-identical to C++ Table::encode_obs(0)."""
        cards = np.zeros((7, NUM_RANKS), dtype=np.uint8)
        cards[0] = self.my_hand
        cards[1] = self.played[0]
        cards[2] = self.played[1]
        cards[3] = self.played[2]
        if self.bottom_revealed:
            cards[4] = self.bottom
        if self.table_owner >= 0:
            cards[5] = np.asarray(self.table_action.counts, dtype=np.uint8)
        cards[6] = self.unknown_pool()

        pub = np.zeros(PUBLIC_BYTES, dtype=np.uint8)
        if int(self.phase) < 4:
            pub[int(self.phase)] = 1
        if self.rule_spec.rule_index != 0 and self.first_caller >= 0:
            pub[4 + self.first_caller] = 1
        pub[7 + (self.caller if self.caller >= 0 else 3)] = 1
        if self.phase == Phase.ROB and self.temp_landlord >= 0:
            pub[11 + self.temp_landlord] = 1
        else:
            pub[11 + 3] = 1
        pub[15 + (self.landlord if self.landlord >= 0 else 3)] = 1
        pub[19 + (self.table_owner if self.table_owner >= 0 else 3)] = 1

        for s in range(3):
            pub[23 + s] = self.hand_sizes[s]
            pub[26 + s] = self.play_turns[s]
        pub[29 + min(self.pass_count, 2)] = 1

        rmask = self._rob_eligible_mask()
        for s in range(3):
            pub[32 + s] = 1 if (rmask & (1 << s)) else 0
        pub[35] = self.robs
        pub[36] = self.bombs
        pub[37] = self.rockets
        pub[38] = 1 if self.bottom_revealed else 0

        for s in range(3):
            ds = DoubleState.UNKNOWN if self.phase == Phase.DOUBLE else self.double_states[s]
            pub[39 + s * 3 + int(ds)] = 1

        for i, (bs, code) in enumerate(self.bid_log[:4]):
            base = 48 + i * 7
            pub[base + bs] = 1
            pub[base + 3 + code] = 1

        if self.table_owner >= 0:
            if int(self.table_action.kind) < 15:
                pub[76 + int(self.table_action.kind)] = 1
            if int(self.table_action.main) < 15:
                pub[91 + int(self.table_action.main)] = 1
            pub[106] = self.table_action.run

        pub[107 + self.rule_spec.rule_index] = 1

        total_h = len(self.hist)
        cap = max(1, max(hist_cap, total_h)) if full_history else max(1, hist_cap)
        count = min(total_h, cap)
        start = total_h - count

        hist = np.zeros((cap, HIST_EVENT_BYTES), dtype=np.uint8)
        mask = np.zeros((cap,), dtype=np.bool_)
        for i in range(count):
            act, seat = self.hist[start + i]
            hist[i, :ACTION_REC_BYTES] = np.frombuffer(act.raw, dtype=np.uint8)
            hist[i, 19] = seat
            mask[i] = True

        cards.setflags(write=False)
        pub.setflags(write=False)
        hist.setflags(write=False)
        mask.setflags(write=False)
        return PolicyView(
            seat=0,
            rule_id=self.rule_id,
            phase=self.phase,
            cards=cards,
            public=pub,
            hist=hist,
            mask=mask,
            hist_len=count,
        )
