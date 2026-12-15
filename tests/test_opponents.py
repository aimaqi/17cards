from __future__ import annotations

from collections import Counter
import random
import sys

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.check_opponents import check_deal, observation
from ddz.env.env import Env
from ddz.env.rules import parse_cards_text
from ddz.env.types import Action, ActionKind, Deal
from ddz.eval import assets, public
from ddz.train import arena


def moves(text, rule, table=None):
    counts = parse_cards_text(text)
    raw = _ddz_cpp.generate_legal_play_moves(counts, table.raw if table else bytes(19),
                                             table is None, rule)
    return [Action.from_array(row) for row in raw]


def entire(text, rule, table=None):
    return [a for a in moves(text, rule, table) if a.counts == tuple(parse_cards_text(text))]


@pytest.mark.parametrize("lead,response,classic,fixed", [
    ("333444555AAA", "777888999JJQ", True, False),
    ("777888999JJQ", "333444555AAA", False, True),
    ("333444555666", "777888999JJQ", True, False),
    ("333444555666", "777888999TTT", True, True),
    ("3334445556669999", "TTTJJJQQQKKK8A2D", True, False),
    ("3334445556669999", "2222", True, True),
    ("33344455", "66677788", True, True),
])
def test_fixed_detector_and_classic_explicit_declarations(lead, response, classic, fixed):
    for rule, answer in (("classic_rob_v1", classic), ("dz_fixed_v1", fixed)):
        declarations = [a for a in entire(lead, rule) if a.kind == ActionKind.AIRPLANE_SINGLE]
        assert declarations
        for table in declarations:
            assert bool(entire(response, rule, table)) is answer
            assert any(_ddz_cpp.action_beats(c.raw, table.raw, rule)
                       for c in entire(response, rule)) is answer


def test_fixed_comparison_accepts_alternate_declarations_on_either_side():
    lead = entire("333444555666", "dz_fixed_v1")
    reply = entire("777888999TTT", "dz_fixed_v1")
    assert len(lead) == len(reply) == 3
    for table in lead:
        for candidate in reply:
            assert _ddz_cpp.action_beats(candidate.raw, table.raw, "dz_fixed_v1")
            assert not _ddz_cpp.action_beats(table.raw, candidate.raw, "dz_fixed_v1")
            if table.kind != candidate.kind:
                assert not _ddz_cpp.action_beats(candidate.raw, table.raw, "classic_rob_v1")


def test_bid_thresholds_use_only_public_phase_and_own_hand():
    cards = np.zeros((7, 7, 15), np.uint8)
    pub = np.zeros((7, 109), np.uint8)
    pub[np.arange(7), [0, 0, 1, 1, 2, 2, 3]] = 1
    cards[:, 0, 14] = 1
    cards[[1, 3, 5], 0, 12] = 1
    cards[2:, 0, 13] = 1
    cards[4, 0, 12] = 1
    cards[5:, 0, 3] = 4
    b = dict(cards=cards, public=pub)
    expected = [0, 1, 0, 1, 0, 1, 0]
    assert public.fixed_bid(b).tolist() == expected
    cards[:, 1:] = 4
    pub[:, 4:] = 1
    assert public.fixed_bid(b).tolist() == expected


def test_hidden_hands_never_reach_legacy_adapter():
    env = Env()
    env.reset(50123, "dz_fixed_v1")
    l = env.landlord
    down, up = (l+1) % 3, (l+2) % 3
    _, b = observation(env, l)
    before = public.row_info(b, 0)
    hands = [env.hand_of(i) for i in range(3)]
    hands[l] -= env.public_bottom
    hands[down], hands[up] = hands[up], hands[down]
    env.reset(50123, "dz_fixed_v1", Deal(hands=tuple(map(tuple, hands)),
                                        bottom=tuple(env.public_bottom), landlord=l))
    _, b = observation(env, l)
    after = public.row_info(b, 0)
    assert vars(before) == vars(after) and "all_handcards" not in vars(before)
    assert before.other_hand_cards == sorted(before.other_hand_cards)
    assert len(before.three_landlord_cards) == 3


def test_frozen_assets_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="DouZero"):
        assets.use_douzero()
    with pytest.raises(ValueError, match="SHA-256"):
        assets.weights("douzero-wp")
    fake = tmp_path / "bin" / "python3.7"
    fake.parent.mkdir()
    fake.write_bytes(b"unexpected runtime")
    monkeypatch.setattr(assets, "PERFECT_PYTHON", fake)
    with pytest.raises(ValueError, match="SHA-256"):
        assets.perfect_runtime()


@pytest.mark.skipif(not (assets.ROOT / "DouZero").is_dir(), reason="optional pinned DouZero")
def test_official_referee_matches_full_deals_and_ambiguous_planes():
    assets.use_douzero()
    from douzero.env.game import GameEnv
    stats = Counter()
    for seed in range(7):
        check_deal(arena.DEV_BASE+seed, random.Random(seed), stats)
    assert stats["deals"] == 7 and stats["decisions"] > 60
    for table in ("333444555666", "333444555AAA", "777888999JJQ", "3334445556669999",
                  "333444555666AAA2", "333444555222", "JJJQQQKKKAAA"):
        for response in ("777888999JJQ", "333444555AAA", "TTTJJJQQQKKK8A2D", "777888999TTT", "2222XD"):
            ref = GameEnv({})
            ref.acting_player_position = "landlord_down"
            ref.info_sets["landlord_down"].player_hand_cards = list(public.expand(parse_cards_text(response).tobytes()))
            ref.card_play_action_seq = [list(public.expand(parse_cards_text(table).tobytes()))]
            official = set(map(tuple, ref.get_legal_card_play_actions()))
            for decl in entire(table, "dz_fixed_v1"):
                assert {public.expand(a.raw[:15]) for a in moves(response, "dz_fixed_v1", decl)} == official


@pytest.mark.parametrize("name", list(assets.WEIGHTS))
def test_external_adapters_batched_and_replay(name):
    if not (assets.ROOT / "DouZero").is_dir() or not (assets.ROOT / assets.WEIGHTS[name][0]).is_dir():
        pytest.skip("optional external opponent")
    if name == "perfectdou":
        if sys.platform != "linux" or not assets.PERFECT_PYTHON.is_file():
            pytest.skip("optional Python 3.7 worker")
        from ddz.eval.perfect import PerfectDou
        player = PerfectDou(1)
    else:
        from ddz.eval.douzero import DouZero
        player = DouZero(name, torch.device("cpu"))
    try:
        if name == "perfectdou":
            assert min(player.self_test(1)["positions"].values()) > 0
        pool = _ddz_cpp.EnvPool(2, 4, False)
        for mode in ("fixed", "shared"):
            rows = arena.play_batch(pool, (player, player), [arena.DEV_BASE+1], mode, "cpu", False)
            assert arena.paired_score(rows, mode) == 0
            for row in rows:
                arena.replay(row)
        # Unequal rows, different relative seats and different candidate counts.
        pool.reset_generation([_ddz_cpp.EpisodeSpec(i, arena.DEV_BASE+i, "dz_fixed_v1", [0]*3)
                               for i in range(5)])
        for _ in range(8):
            b, = pool.gather_batches(True, 16)
            picks = player.choose(b)
            for i, pick in enumerate(picks):
                lo, hi = b["offsets"][i:i+2]
                one = {k: b[k][i:i+1] for k in ("public", "cards", "hist", "mask")}
                one.update(legal_rec=b["legal_rec"][lo:hi], offsets=np.array([0, hi-lo], np.int32))
                assert player.choose(one).tolist() == [pick]
            pool.step_batches(b["slot_ids"], b["seats"], picks, np.zeros(len(picks), np.float32))
    finally:
        if name == "perfectdou":
            player.close()
