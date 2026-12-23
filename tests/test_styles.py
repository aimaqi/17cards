"""P4-5 style isolation, full layouts, paired replication and risk gates."""
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.advisor import _print_advice
from ddz.cli.bench_search import replay
from ddz.env.rules import parse_cards_text
from ddz.env.types import Action, ActionKind, Phase
from ddz.nn.model import Model, load_arch_config
from ddz.nn.opponent import OpponentModel
from ddz.search import deadline
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.landlord import opening_turns
from ddz.search.styles import assess, pressure, response_logits, sacrifices_bomb, style_panel


def opening():
    env = replay(9223372036996789005, [1, 1, 0, 1, 1, 0, 1])
    return env.observe(env.landlord), env.legal(env.landlord)


def moves(hand):
    raw = _ddz_cpp.generate_legal_play_moves(hand, bytes(19), True, 'classic_rob_v1')
    return [Action.from_array(r) for r in raw]


@pytest.mark.parametrize('text', ['33344455', '33345678K', '3333445566', '33445567XD'])
def test_partition_matches_exhaustive_play_including_wings_and_rocket(text):
    @lru_cache(None)
    def solve(raw):
        hand = np.frombuffer(raw, np.uint8)
        if not hand.any():
            return 0
        return 1 + min(solve((hand-a.to_numpy()[:15]).tobytes()) for a in moves(hand))

    hand = parse_cards_text(text)
    legal = moves(hand)
    expected = [solve((hand-a.to_numpy()[:15]).tobytes()) for a in legal]
    assert opening_turns(legal, hand) == expected
    assert all(x >= y for x, y in zip(opening_turns(legal, hand, budget=0), expected))


def test_history_pressure_is_relative_and_ignores_teammate_and_padding():
    v, _ = opening()
    assert pressure(v) == (0., 0.)
    hist = np.zeros((8, 20), np.uint8)
    hist[:, [15, 16, 19]] = [[1, 2, 0], [0, 15, 1], [1, 12, 2], [0, 15, 0],
                              [0, 15, 1], [1, 3, 2], [1, 4, 0], [1, 12, 1]]
    obs = replace(v, hist=hist, mask=np.arange(8) < 7, hist_len=7)
    down, up = pressure(obs)
    assert down == -.25 and up == pytest.approx(1/3)
    panel = style_panel(obs, 3).reshape(3, 4, 2)
    assert np.allclose(panel, [[0, 0], [1, 1], [-1, -1], [down, up]])


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_tendencies_only_perturb_responses_to_landlord(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    pub = torch.zeros((5, 109), dtype=torch.uint8, device=device)
    pub[:, 3] = pub[:, 16] = pub[:, 20] = 1
    pub[:, 23] = 10
    pub[2, 20], pub[2, 21] = 0, 1
    pub[3, 23] = 1
    pub[4, 15], pub[4, 16] = 1, 0
    rec = torch.zeros((10, 19), dtype=torch.uint8, device=device)
    rec[1::2, 15] = rec[1::2, 18] = 1
    logits = torch.zeros(10, device=device)
    owner = torch.arange(5, device=device).repeat_interleave(2)
    original = response_logits(logits, pub, rec, owner, torch.zeros(5, device=device))
    assert torch.equal(original, logits)
    shifted = response_logits(logits, pub, rec, owner, torch.tensor([1., -1, 1, 1, 1], device=device))
    assert shifted[1] > 0 and shifted[3] < 0 and (shifted[4:] == 0).all()
    assert (shifted[::2] == 0).all() and (logits == 0).all()


def test_score_styles_collapse_per_deal_and_block_fragile_bomb_splits():
    v, legal = opening()
    split = next(a for a in legal if a.kind == ActionKind.FOUR_TWO_SINGLE)
    plain = next(a for a in legal if a.kind == ActionKind.SINGLE and not sacrifices_bomb(v.cards[0], a))
    bomb = next(a for a in legal if a.kind == ActionKind.BOMB)
    assert sacrifices_bomb(v.cards[0], split) and not sacrifices_bomb(v.cards[0], bomb)
    scores = np.tile([[0, 9], [0, 0], [0, 6], [0, 3]], (5, 1))
    avg, report, _ = assess(v, [plain, split], scores, None, np.zeros_like(scores, bool))
    assert avg.shape == (5, 2) and np.allclose(avg[:, 1], 5)
    assert not report.approved and report.gains == (9, 0, 6, 3)
    scores[1::4, 1] = 3
    _, report, _ = assess(v, [plain, split], scores, None, np.zeros_like(scores, bool))
    assert report.approved


def test_immediate_farmer_finish_loss_is_measured_in_actual_points():
    v, legal = opening()
    scores = np.tile([[-16, -8], [32, -32], [8, 8], [8, 8]], (3, 1))
    early = np.zeros_like(scores, bool)
    early[::4, 0] = True
    early[1::4, 1] = True
    _, report, _ = assess(v, legal[:2], scores, None, early)
    assert report.early_losses == (.25, .25)
    assert report.penalty == 4.


def engine(tmp_path, monkeypatch, legal):
    path = tmp_path/'opponent.pt'
    torch.save(dict(schema='farmer_counts_v1', model=OpponentModel().state_dict()), path)
    cfg = replace(load_search_profile('landlord5'), batch_worlds=4, max_worlds=10,
                  opening_worlds=14, opponent_model=str(path))
    sp = SearchPolicy(Model(load_arch_config('small_v1')).export_policy(), cfg, device='cpu')
    monkeypatch.setattr(sp, '_root_forward', lambda *_: (-np.arange(len(legal)), np.zeros((15, 3))))
    return sp


@pytest.mark.parametrize('abort', [True, False])
def test_only_confirmed_fresh_panels_may_switch(monkeypatch, tmp_path, capsys, abort):
    view, legal = opening()
    sp = engine(tmp_path, monkeypatch, legal)
    progress, batches = [], []

    def simulate(v, matrix, worlds, *args, **kwargs):
        batches.append(len(worlds))
        result = np.full((len(worlds), len(matrix)), 4)
        result[:, 1] = 12
        if len(batches) == 2:
            assert np.array_equal(worlds, np.repeat(worlds[::4], 4, axis=0))
            assert np.array_equal(kwargs['farmer_styles'], style_panel(v, 6))
            kwargs['kept_lead'].fill(True)
            kwargs['early_loss'].fill(False)
            if abort:
                return False, result
        return True, result

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    d = sp.analyze(view, legal, on_progress=progress.append)
    assert all(p.action == legal[0] for p in progress)
    assert batches == [4, 24] and d.switched_from_prior != abort
    if abort:
        assert d.mode == 'fallback_policy' and d.worlds_completed == 4 and d.style_report is None
    else:
        assert d.worlds_completed == 10 and d.style_report.gains == (8.,)*4
        _print_advice(None, view, d, show_belief=False)
        assert '按历史' in capsys.readouterr().out


def test_farmers_and_auction_are_frozen(monkeypatch, tmp_path):
    v, legal = opening()
    sp = engine(tmp_path, monkeypatch, legal)
    monkeypatch.setattr(deadline, 'infer_hands', lambda *_: pytest.fail('inference off role'))
    for seat in (1, 2):
        pub = v.public.copy()
        pub[15], pub[15+seat] = 0, 1
        d = sp.analyze(replace(v, public=pub), legal)
        assert d.mode == 'policy_only' and not d.style_report and d.action == legal[0]
    for phase in (Phase.CALL, Phase.ROB, Phase.DOUBLE):
        assert sp.analyze(replace(v, phase=phase), legal).mode == 'bid_policy'


def test_compare_pass_both_covers_even_when_screen_favors_passing(monkeypatch, tmp_path):
    prefix = [1, 0, 1, 1, 0, 1, 0, 10, 0, 3, 1, 0, 0, 9, 0, 0, 8, 1,
              0, 0, 19, 0, 0, 9, 0, 0, 0, 3, 1, 0, 1, 0, 0, 2]
    env = replay(9223372037025776257, prefix)
    view, legal = env.observe(env.landlord), env.legal(env.landlord)
    assert [a.cards_str() for a in legal] == ['', 'A', '2']
    sp = engine(tmp_path, monkeypatch, legal)
    monkeypatch.setattr(sp, '_root_forward', lambda *_: (np.array([0., 1., 2.]), np.zeros((15, 3))))
    calls = []

    def simulate(v, matrix, worlds, *args, **kwargs):
        calls.append(matrix[:, 16].tolist())
        outcome = np.zeros((len(worlds), len(matrix)), int)
        outcome[:, matrix[:, 15] == 0] = 16
        if len(calls) == 2:
            assert kwargs['kept_lead'] is None
            kwargs['early_loss'].fill(False)
            kwargs['early_loss'][:, matrix[:, 15] == 0] = True
            outcome[:, matrix[:, 15] == 0] = -8
            outcome[:, matrix[:, 16] == 11] = 8
        return True, outcome

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    d = sp.analyze(view, legal)
    assert len(calls) == 2 and calls[1] == [12, 15, 11]
    assert d.action == legal[1] and d.style_report.alternatives == 2
    assert d.candidates[0].action == legal[2] and d.candidates[1].action == legal[1]


def test_early_joker_spend_must_withstand_each_opponent():
    v, _ = opening()
    v = replace(v, cards=v.cards.copy())
    v.cards[0] = parse_cards_text('33789JQQ2D')
    joker = next(a for a in moves(v.cards[0]) if a.main == 14)
    pair = [Action.simple(ActionKind.PASS), joker]
    scores = np.tile([[0, 10], [0, 2], [0, 4], [0, 8]], (4, 1))
    scores[1::4, 1] = [-8, -8, 10, 10]
    early = np.zeros_like(scores, bool)
    _, report, _ = assess(v, pair, scores, None, early)
    assert not report.approved and report.penalty > 0
    v = replace(v, public=v.public.copy())
    v.public[24] = 2
    _, urgent, _ = assess(v, pair, scores, None, early)
    assert urgent.approved


def test_nonterminal_bomb_prior_requires_independent_pass_check(tmp_path, monkeypatch):
    env = replay(9223372037029776429, [1, 0, 1, 1, 1, 0, 0, 75, 0, 0, 15, 9, 0])
    view, legal = env.observe(env.landlord), env.legal(env.landlord)
    assert [a.kind for a in legal] == [ActionKind.PASS, ActionKind.BOMB]
    sp = engine(tmp_path, monkeypatch, legal)
    monkeypatch.setattr(sp, '_root_forward', lambda *_: (np.array([0., 1.]), np.zeros((15, 3))))
    calls = []

    def simulate(v, matrix, worlds, *args, **kwargs):
        calls.append(len(worlds))
        if len(calls) == 1:
            return True, np.tile([16, -8], (len(worlds), 1))
        kwargs['early_loss'].fill(False)
        return True, np.tile([-16, 8], (len(worlds), 1))

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    d = sp.analyze(view, legal)
    assert d.action == legal[0] and calls == [4, 24]
    assert d.style_report.gains == (24.,)*4 and d.switched_from_prior
    # The P4-4 comparison arm must retain its original single-screen behavior.
    sp.profile = replace(sp.profile, profile_id='landlord4')
    calls.clear()
    d = sp.analyze(view, legal)
    assert d.action == legal[1] and calls == [4] and d.style_report is None
