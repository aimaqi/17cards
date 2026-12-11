from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Tuple

import numpy as np
import torch

Seat = int  # absolute 0..2
PolicyID = str

NUM_RANKS = 15
ACTION_REC_BYTES = 19
HIST_EVENT_BYTES = 20
PUBLIC_BYTES = 109
CARDS_PLANES = 7
NUM_VALUE_BINS = 85

RANK_NAMES: Tuple[str, ...] = (
    "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "SJ", "BJ"
)


class ActionKind(IntEnum):
    PASS = 0
    SINGLE = 1
    PAIR = 2
    TRIPLE = 3
    TRIPLE_SINGLE = 4
    TRIPLE_PAIR = 5
    STRAIGHT = 6
    PAIR_CHAIN = 7
    TRIPLE_CHAIN = 8
    AIRPLANE_SINGLE = 9
    AIRPLANE_PAIR = 10
    FOUR_TWO_SINGLE = 11
    FOUR_TWO_PAIR = 12
    BOMB = 13
    ROCKET = 14
    NO_CALL = 15
    CALL = 16
    NO_ROB = 17
    ROB = 18
    NO_DOUBLE = 19
    DOUBLE = 20


class Phase(IntEnum):
    CALL = 0
    ROB = 1
    DOUBLE = 2
    PLAY = 3
    DONE = 4


class DoubleState(IntEnum):
    UNKNOWN = 0
    NO = 1
    YES = 2


KIND_NAMES: Tuple[str, ...] = (
    "PASS", "SINGLE", "PAIR", "TRIPLE", "TRIPLE+1", "TRIPLE+2",
    "STRAIGHT", "PAIR_CHAIN", "TRIPLE_CHAIN", "AIRPLANE+1", "AIRPLANE+2",
    "4+2S", "4+2P", "BOMB", "ROCKET",
    "NO_CALL", "CALL", "NO_ROB", "ROB", "NO_DOUBLE", "DOUBLE",
)

KIND_CN_NAMES: Tuple[str, ...] = (
    "不出", "单张", "对子", "三张", "三带一", "三带二",
    "顺子", "连对", "连三", "飞机带单", "飞机带对",
    "四带二单", "四带两对", "炸弹", "王炸",
    "不叫", "叫地主", "不抢", "抢地主", "不加倍", "加倍",
)


@dataclass(frozen=True)
class Action:
    """Immutable 19-byte ActionRec value matching SPEC Section 2 ABI."""

    raw: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.raw, bytes) or len(self.raw) != ACTION_REC_BYTES:
            raise ValueError(f"Action.raw must be 19 bytes, got {type(self.raw)} len={len(self.raw)}")

    @classmethod
    def from_array(cls, arr: np.ndarray) -> Action:
        a = np.ascontiguousarray(arr, dtype=np.uint8)
        if a.shape != (ACTION_REC_BYTES,):
            raise ValueError(f"Expected uint8[19], got shape {a.shape}")
        return cls(raw=a.tobytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> Action:
        return cls(raw=bytes(data))

    @classmethod
    def simple(cls, kind: ActionKind) -> Action:
        buf = bytearray(ACTION_REC_BYTES)
        buf[15] = int(kind)
        buf[16] = 15  # MAIN_NONE
        return cls(raw=bytes(buf))

    @property
    def counts(self) -> Tuple[int, ...]:
        return tuple(self.raw[:15])

    @property
    def kind(self) -> ActionKind:
        return ActionKind(self.raw[15])

    @property
    def main(self) -> int:
        return self.raw[16]

    @property
    def run(self) -> int:
        return self.raw[17]

    @property
    def n(self) -> int:
        return self.raw[18]

    @property
    def key(self) -> Tuple[int, int, int, Tuple[int, ...]]:
        """Canonical ordering & deduplication key: (kind, main, run, counts)."""
        return (self.raw[15], self.raw[16], self.raw[17], self.counts)

    def to_numpy(self) -> np.ndarray:
        return np.frombuffer(self.raw, dtype=np.uint8).copy()

    def cards_str(self) -> str:
        parts = []
        for r in range(NUM_RANKS):
            c = self.raw[r]
            if c:
                parts.extend([RANK_NAMES[r]] * c)
        return " ".join(parts)

    def pretty(self, cn: bool = False) -> str:
        k = int(self.raw[15])
        name = KIND_CN_NAMES[k] if cn else KIND_NAMES[k]
        if k == ActionKind.PASS or k >= ActionKind.NO_CALL:
            return name
        return f"{name}[{self.cards_str()}]"

    def __lt__(self, other: Action) -> bool:
        return self.key < other.key

    def __repr__(self) -> str:
        return f"Action({self.pretty()})"


@dataclass(frozen=True)
class Deal:
    hands: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]
    bottom: Tuple[int, ...]
    landlord: int = -1
    first_caller: int = -1


@dataclass(frozen=True)
class PolicyView:
    """Strictly isolated actor observation: own hand + public state + public history ONLY."""

    seat: Seat
    rule_id: str
    phase: Phase
    cards: np.ndarray   # uint8 [7, 15]
    public: np.ndarray  # uint8 [109]
    hist: np.ndarray    # uint8 [H, 20]
    mask: np.ndarray    # bool [H]
    hist_len: int


@dataclass(frozen=True)
class PrivateLabel:
    """Training-only private state for Critic and Belief supervision."""

    private: np.ndarray  # uint8 [3, 15]: rel1 hand, rel2 hand, unrevealed bottom


@dataclass(frozen=True)
class CSR:
    rec: torch.Tensor      # uint8 [A, 19]
    offsets: torch.Tensor  # int32 [B + 1]


@dataclass(frozen=True)
class ActorBatch:
    cards: torch.Tensor   # uint8 [B, 7, 15]
    public: torch.Tensor  # uint8 [B, 109]
    hist: torch.Tensor    # uint8 [B, H, 20]
    mask: torch.Tensor    # bool [B, H]


@dataclass(frozen=True)
class StepResult:
    done: bool
    reward: torch.Tensor  # int64 [3], absolute seat order
    redealt: bool
    liveness_fault: bool = False
    spring: bool = False
