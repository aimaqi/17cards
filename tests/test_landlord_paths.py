"""P4-3 public planning, independent confirmation and frozen-role regressions."""
from dataclasses import replace

import numpy as np
import pytest

from ddz import _ddz_cpp
from ddz.cli.advisor import _print_advice
from ddz.cli.bench_search import replay
from ddz.env.rules import parse_cards_text
from ddz.env.types import Action, ActionKind
from ddz.nn.model import Model, load_arch_config
from ddz.search import deadline
from ddz.search.candidates import select_root_candidates
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.landlord import BOMBS, phase_name, plan_indices, remaining_turns, robust_gain


def opening():
    env = replay(9223372036996789005, [1, 1, 0, 1, 1, 0, 1])
    seat, = env.pending()
    return env.observe(seat), env.legal(seat)


def engine(monkeypatch, logits):
    p = replace(load_search_profile('landlord3'), batch_worlds=4, max_worlds=10, opening_worlds=14)
    sp = SearchPolicy(Model(load_arch_config('small_v1')).export_policy(), p, device='cpu')
    monkeypatch.setattr(sp, '_root_forward', lambda *_: (logits, np.zeros((15, 3), np.float32)))
    return sp


def test_lead_plans_consider_attachments_and_repeated_wings():
    rule = 'classic_rob_v1'
    hand = parse_cards_text('33345678K')
    assert remaining_turns(hand - parse_cards_text('333K'), rule) == 1
    assert remaining_turns(hand - parse_cards_text('3334'), rule) > 1
    assert remaining_turns(parse_cards_text('33344455'), rule) == 1
    assert remaining_turns(parse_cards_text(''), rule) == 0
    view, legal = opening()
    assert phase_name(view) == 'opening'
    assert len(legal) == 151
    logits = -np.arange(len(legal))
    idx = plan_indices(view, legal, range(len(legal)), 20)
    sel = select_root_candidates(legal, logits, 20, 20, idx)
    assert len(set(sel.actions)) == 20 and sel.actions[0] == legal[0]
    assert {a for a in legal if a.kind in BOMBS} <= set(sel.actions)
    assert {a.kind for a in legal} == {a.kind for a in sel.actions}
    assert ActionKind.TRIPLE_PAIR in {a.kind for a in sel.actions}


def test_response_preserves_pass_cheapest_highest_rocket_and_all_bombs():
    view, _ = opening()
    cards = view.cards.copy()
    cards[0] = parse_cards_text('444455556789TJQKA2XD')
    public = view.public.copy()
    public[22] = 0
    view = replace(view, cards=cards, public=public)
    table, = _ddz_cpp.generate_legal_play_moves(parse_cards_text('3'), bytes(19), True, view.rule_id)
    legal = [Action.from_array(a) for a in _ddz_cpp.generate_legal_play_moves(
        cards[0], table.tobytes(), False, view.rule_id)]
    assert len(legal) > 14 and phase_name(view) == 'response'
    order = sorted(range(len(legal)), key=lambda i: abs(legal[i].main-7))
    logits = -np.argsort(order)
    idx = plan_indices(view, legal, order, 14)
    sel = select_root_candidates(legal, logits, 20, 14, idx)
    assert all(a in sel.actions for a in legal if a.kind != ActionKind.SINGLE or a.main in (1, 14))
    assert sel.actions[0] == legal[order[0]]


@pytest.mark.parametrize('outcome', ['confirm', 'reverse', 'abort', 'outlier', 'bad_shape', 'nan'])
def test_confirmation_is_fresh_and_cannot_leak_a_tentative_switch(monkeypatch, capsys, outcome):
    view, legal = opening()
    sp = engine(monkeypatch, -np.arange(len(legal)))
    bomb = next(a for a in legal if a.kind == ActionKind.BOMB)
    batches, progress = [], []

    def simulate(view, candidates, worlds, *args, **kw):
        batches.append((len(candidates), len(worlds), kw['base_seed']))
        scores = np.full((len(worlds), len(candidates)), -4.)
        scores[:, 0] = 2
        scores[:, (candidates == bomb.to_numpy()).all(axis=1)] = 8
        if len(batches) == 2:
            assert np.array_equal(candidates[1], bomb.to_numpy())
            if outcome == 'abort':
                return False, scores
            if outcome == 'reverse':
                scores[:, 1] = -1
            if outcome == 'outlier':
                scores[:, 1] = 1
                scores[-1, 1] = 512
            if outcome == 'bad_shape':
                scores = scores[:-1]
            if outcome == 'nan':
                scores[1, 1] = np.nan
        return True, scores

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    d = sp.analyze(view, legal, rng=np.random.default_rng(42), on_progress=progress.append)
    assert [x[:2] for x in batches] == [(20, 4), (2, 10)]
    assert batches[0][-1] != batches[1][-1]
    assert progress and all(p.action == legal[0] for p in progress)
    assert d.action == (bomb if outcome == 'confirm' else legal[0])
    assert d.screen_worlds == 4 and len(d.screening) == 20
    if outcome in ('abort', 'bad_shape', 'nan'):
        assert d.mode == 'fallback_policy' and d.worlds_completed == 4 and d.discarded_batches == 1
    else:
        assert d.worlds_completed == 14 and len(d.candidates) == 2
        _print_advice(None, view, d, show_belief=False)
        text = capsys.readouterr().out
        assert '初筛 20' in text and '独立复核 10' in text and '炸弹' in text


@pytest.mark.parametrize('high,bomb,size', [(False, False, 6), (True, False, 10), (False, True, 10)])
def test_high_stakes_and_bombs_expand_confirmation(monkeypatch, high, bomb, size):
    view, legal = opening()
    view = replace(view, public=view.public.copy())
    view.public[26] = 1
    view.public[35] = 2 if high else 1
    assert phase_name(view) == 'lead'
    sp = engine(monkeypatch, -np.arange(len(legal)))
    other = next(a for a in legal if a.kind == ActionKind.BOMB) if bomb else legal[1]
    batches = []

    def simulate(view, candidates, worlds, *args, **kwargs):
        batches.append(len(worlds))
        win = (candidates == other.to_numpy()).all(axis=1)
        return True, np.tile(win.astype(int), (len(worlds), 1))

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    assert sp.analyze(view, legal).action == other
    assert batches == [4, size]


def test_win_on_only_one_deal_never_suffices():
    assert not robust_gain(np.array([[1, 1], [1, 1], [-128, 256]]))
    assert robust_gain(np.array([[1, 2], [1, 1], [-128, 256]]))


def test_farmers_and_bids_skip_all_landlord_interventions(monkeypatch):
    view, legal = opening()
    sp = engine(monkeypatch, np.arange(len(legal)))
    sp.finish_guard = True
    monkeypatch.setattr(deadline, 'best_finish', lambda *_: pytest.fail('finish guard on frozen seat'))
    for relative in (1, 2):
        public = view.public.copy()
        public[15] = 0
        public[15 + relative] = 1
        d = sp.analyze(replace(view, public=public), legal)
        assert d.mode == 'policy_only' and d.action == legal[-1] and not d.screening
    env = replay(9223372036996789005, [])
    seat, = env.pending()
    actions = env.legal(seat)
    sp = engine(monkeypatch, np.arange(len(actions)))
    d = sp.analyze(env.observe(seat), actions)
    assert d.mode == 'bid_policy' and d.action == actions[-1]


def test_incomplete_endgame_uses_only_confirmed_solver_scores(monkeypatch):
    view, legal = opening()
    sp = engine(monkeypatch, -np.arange(len(legal)))
    monkeypatch.setattr(deadline, 'should_use_endgame', lambda *a, **kw: True)
    from ddz.search.sampler import EnumeratedWorlds
    monkeypatch.setattr(deadline, 'enumerate_worlds', lambda *a, **k:
                        EnumeratedWorlds(True, False, False, 0., np.empty(0), np.empty(0)))
    samples = []
    def solve(view, matrix, worlds, *args, **kwargs):
        samples.append(worlds.copy())
        result = np.zeros((len(worlds), len(matrix)))
        result[:, -1] = 5
        return True, result, 100
    monkeypatch.setattr(deadline, 'solve_endgame_batch', solve)
    d = sp.analyze(view, legal, rng=np.random.default_rng(51))
    assert d.mode == 'endgame_sample' and d.nodes_searched == 200
    assert len(d.screening) == len(legal) and d.switched_from_prior
    assert len(samples) == 2 and not np.array_equal(samples[0], samples[1][:4])


def test_no_search_after_dispatch_deadline_or_uncompetitive_screen(monkeypatch):
    view, legal = opening()
    sp = engine(monkeypatch, -np.arange(len(legal)))
    calls = []
    def simulate(view, candidates, worlds, *a, **kw):
        calls.append(len(worlds))
        return True, np.ones((len(worlds), len(candidates)))
    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    d = sp.analyze(view, legal)
    assert d.action == legal[0] and d.screen_worlds == 4 and calls == [4]
    sp.profile = replace(sp.profile, soft_budget_ms=0, stop_dispatch_ms=0)
    monkeypatch.setattr(deadline, 'plan_indices', lambda *a: pytest.fail('planned past cutoff'))
    d = sp.analyze(view, legal)
    assert d.mode == 'fallback_policy' and d.action == legal[0] and calls == [4]


def test_profitable_bomb_rejected_when_worst_decile_deteriorates(monkeypatch, capsys):
    view, legal = opening()
    view = replace(view, public=view.public.copy())
    view.public[35] = 0
    sp = engine(monkeypatch, -np.arange(len(legal)))
    sp.profile = replace(sp.profile, opening_worlds=104)
    bomb = next(a for a in legal if a.kind == ActionKind.BOMB)

    def simulate(view, candidates, worlds, *args, **kwargs):
        scores = np.full((len(worlds), len(candidates)), 16)
        scores[:, (candidates == bomb.to_numpy()).all(axis=1)] = 20
        if len(candidates) == 2:
            scores[:5, 1] = -16
        return True, scores

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    d = sp.analyze(view, legal)
    assert d.risk_penalty == 7 and 0 < d.candidates[1].j_score < d.risk_penalty
    assert d.action == legal[0] and not d.switched_from_prior
    _print_advice(None, view, d, show_belief=False)
    assert '最差一成分牌' in capsys.readouterr().out


def test_tail_penalty_uses_each_actions_own_distribution():
    from ddz.search.landlord import downside_penalty
    scores = np.array([[-4, 12], [12, -8]] + [[16, 16]] * 9)
    assert downside_penalty(scores) == 1
    assert downside_penalty(scores[::-1]) == 1
    assert downside_penalty(scores[:, ::-1]) == 0
