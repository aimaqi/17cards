from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from ddz import _ddz_cpp
from ddz.cli.check_finishes import inspect_table
from ddz.env.finish import best_finish, guard_picks, provably_maximal
from ddz.env.rules import parse_cards_text
from ddz.env.types import Action, Phase, PolicyView
from ddz.nn.model import Model, load_arch_config
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.train.arena import play_indices


def position(hand, unseen):
    cards = np.zeros((7, 15), dtype=np.uint8)
    cards[0] = parse_cards_text(hand)
    cards[6] = parse_cards_text(unseen)
    public = np.zeros(109, dtype=np.uint8)
    public[3] = public[15] = public[38] = public[108] = 1
    public[23] = int(cards[0].sum())
    view = PolicyView(0, "classic_rob_v1", Phase.PLAY, cards, public,
                      np.empty((0, 20), np.uint8), np.empty(0, bool), 0)
    rec = _ddz_cpp.generate_legal_play_moves(cards[0], bytes(19), True, view.rule_id)
    return view, tuple(Action.from_array(a) for a in rec)


@pytest.mark.parametrize("hand,unseen,protect", [
    ("TTTT", "347779AAAD", True),  # Last-hand bomb, no higher score possible.
    ("XD", "347779AAA", True),
    ("33344455", "69TJKA", True),
    ("333344", "6789", False),  # Can still play a bomb separately.
    ("333444XD", "69TJKA", False),  # Rocket as wings.
    ("88", "33334A", False),
    ("88", "347XD", False),
    ("346", "579", False),  # No legal way to finish.
])
def test_public_finish_and_batched_guard(hand, unseen, protect):
    view, actions = position(hand, unseen)
    finish = best_finish(view, actions)
    assert (finish is not None) == protect
    assert best_finish(replace(view, phase=Phase.DOUBLE), actions) is None
    assert best_finish(replace(view, rule_id="other"), actions) is None
    rec = np.stack([a.to_numpy() for a in actions])
    b = dict(cards=np.stack([view.cards]*2), public=np.stack([view.public]*2),
             legal_rec=np.concatenate([rec, rec]), offsets=np.arange(3, dtype=np.int32)*len(rec))
    b["public"][0, 3] = 0
    picks = np.array([0, 0], dtype=np.int32)
    guard_picks(b, picks)
    assert picks.tolist() == [0, actions.index(finish) if protect else 0]


def test_guard_does_not_invoke_network_or_search(monkeypatch):
    policy = Model(load_arch_config("small_v1")).export_policy()
    sp = SearchPolicy(policy, load_search_profile("standard3"), device="cpu", finish_guard=True)
    monkeypatch.setattr(sp, "_root_forward", lambda *a: pytest.fail("unexpected network call"))
    view, actions = position("TTTT", "347779AAAD")
    with pytest.raises(ValueError, match="entire hand"):
        provably_maximal(view.cards, actions[0])
    dec = sp.analyze(view, actions)
    assert dec.action.n == 4 and dec.mode == "maximal_finish"
    assert not dec.worlds_completed and not dec.nodes_searched


def test_avoided_loss_replays_first_deferral_only():
    # A farmer passed with two fives and later lost. Both farmers use A.
    seed = 9223372036864775928
    picks = [53, 1, 0, 0, 3, 3, 2, 2, 0, 0, 3, 1, 2, 2, 0, 0, 0, 7, 0, 1, 0,
             0, 0, 5, 1, 1, 0, 0, 0, 3, 4, 0, 1, 0, 1, 0, 0, 0, 1, 5, 0, 1,
             0, 0, 2, 6, 0, 0, 7, 0, 1, 0, 0, 0, 6, 0, 0, 6, 0, 0, 0]
    result = play_indices(seed, "dz_fixed_v1", picks)
    assert result["reward"] == [2, -1, -1]
    row = dict(seed=seed, rule_id="dz_fixed_v1", seat_policy=[1, 0, 0],
               focal_seat=0, focal_policy=1, picks=picks, **result)
    counts, examples = Counter(), []
    assert inspect_table(row, counts, examples) == 4
    assert counts["affected_tables"] == counts["lost_after_deferring"] == 1
    assert examples[0]["action_index"] == 37 and examples[0]["immediate"] == 1
