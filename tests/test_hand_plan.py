from functools import lru_cache

import numpy as np
import pytest

from ddz import _ddz_cpp, _ddz_search_cpp
from ddz.env.rules import parse_cards_text

RULE = 'classic_rob_v1'


@lru_cache(None)
def brute(state):
    if not any(state):
        return (0,)*6
    h = np.asarray(state, dtype=np.uint8)
    leads = _ddz_cpp.generate_legal_play_moves(h, bytes(19), True, RULE)
    results = []
    for a in leads:
        # Use a different pivot than the C++ solver. Rebuild all legal
        # actions on each remainder, including ambiguous airplane wings.
        if not a[h.nonzero()[0][0]]:
            continue
        single = int(a[15]) == 1
        pair = int(a[15]) == 2
        low = int(a[16]) < 9
        own = (1, int(a[15]) < 13, single and low, pair and low, single, pair)
        sub = brute(tuple(map(int, h-a[:15])))
        results.append(tuple(x+y for x, y in zip(own, sub)))
    return min(results)


def test_exact_plans_and_bomb_preservation():
    rng = np.random.default_rng(5200)
    deck = np.repeat(np.arange(15), [4]*13 + [1, 1])
    hands = [parse_cards_text(s) for s in ('33344455', '222236', '333444555667788', 'XD',
                                         '44XD', '3333456789XD', '22kkkkjjj98888764')]
    hands.extend(np.bincount(rng.choice(deck, size=i % 18, replace=False), minlength=15) for i in range(220))
    x = np.ascontiguousarray(hands, dtype=np.uint8)
    plan = _ddz_search_cpp.plan_hands(x, 4)
    assert np.array_equal(plan, _ddz_search_cpp.plan_hands(x, 1))
    assert plan[:4, :2].tolist() == [[1, 1], [1, 3], [1, 1], [1, 1]]
    for cards, stats in zip(x, plan):
        turns, regular, *detail = brute(tuple(map(int, cards)))
        rest = cards.copy()
        bombs = int((rest == 4).sum())
        rest[rest == 4] = 0
        if rest[13] and rest[14]:
            rest[13:] = 0
            bombs += 1
        protected = bombs+brute(tuple(map(int, rest)))[0]
        assert stats[:7].tolist() == [turns, protected, turns-regular, *detail]
    brute.cache_clear()


def test_invalid_hand_plans():
    empty = np.zeros((0, 15), np.uint8)
    assert _ddz_search_cpp.plan_hands(empty).shape == (0, 10)
    with pytest.raises(ValueError, match='rank count'):
        _ddz_search_cpp.plan_hands(np.full((1, 15), 2, np.uint8))
    high = np.full((1, 15), 2, np.uint8)
    high[:, -2:] = 1
    with pytest.raises(ValueError, match='20 cards'):
        _ddz_search_cpp.plan_hands(high)
    with pytest.raises(ValueError, match='threads'):
        _ddz_search_cpp.plan_hands(empty, 0)
