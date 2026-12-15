"""Rotate only the acting seat's observation to the public DouZero convention."""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ddz.eval.assets import ROLES

RANKS = (*range(3, 15), 17, 20, 30)


@lru_cache(maxsize=32768)
def expand(counts: bytes) -> tuple[int, ...]:
    return tuple(rank for rank, n in zip(RANKS, counts, strict=True) if n for _ in range(n))


def fixed_bid(b: dict) -> np.ndarray:
    """SPEC §7. The output on PLAY rows is a placeholder overwritten by the player."""
    hand = b["cards"][:, 0]
    strength = hand[:, 12] + 2 * hand[:, 13] + 3 * hand[:, 14] + 2 * (hand[:, :13] == 4).sum(1)
    thresholds = b["public"][:, :4] @ np.array([4, 6, 7, 255], dtype=np.int32)
    return (strength >= thresholds).astype(np.int32)


def infoset(cards, public, history, legal):
    """Decode play history (including passes). No table, seed, or hidden hands."""
    if not public[3] or not public[38] or not public[15:18].any():
        raise ValueError("External player requires a revealed PLAY observation")
    landlord = int(public[15:18].argmax())
    me = ROLES[-landlord % 3]
    sizes = {role: int(public[23 + (landlord + i) % 3]) for i, role in enumerate(ROLES)}
    seq, played, last = [], {r: [] for r in ROLES}, {r: [] for r in ROLES}
    last_pid = "landlord"
    for event in history:
        if event[15] > 14:
            continue
        role = ROLES[(int(event[19]) - landlord) % 3]
        if role != ROLES[len(seq) % 3]:
            raise ValueError("Incomplete or misoriented public play history")
        action = list(expand(event[:15].tobytes()))
        seq.append(action)
        played[role].extend(action)
        last[role] = action
        if action:
            last_pid = role
    if me != ROLES[len(seq) % 3]:
        raise ValueError("Incorrect acting seat")
    remaining = np.maximum(cards[4].astype(np.int16) - cards[1 + landlord], 0).astype(np.uint8)
    return SimpleNamespace(
        player_position=me, player_hand_cards=list(expand(cards[0].tobytes())),
        num_cards_left_dict=sizes, three_landlord_cards=list(expand(remaining.tobytes())),
        card_play_action_seq=seq, other_hand_cards=list(expand(cards[6].tobytes())),
        legal_actions=[list(expand(a[:15].tobytes())) for a in legal],
        last_move=list(expand(cards[5].tobytes())), last_two_moves=([[], []] + seq)[-2:][::-1],
        last_move_dict=last, played_cards=played, last_pid=last_pid, bomb_num=int(public[36:38].sum()),
    )


def row_info(b, i):
    start, end = b["offsets"][i:i+2]
    return infoset(b["cards"][i], b["public"][i], b["hist"][i, :b["mask"][i].sum()],
                   b["legal_rec"][start:end])
