"""P4-6 replay fixtures. Only adjudication supplies explicit hidden hands."""
from dataclasses import replace
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from ddz import _ddz_search_cpp
from ddz.cli.advisor import _print_advice
from ddz.cli.bench_search import replay
from ddz.cli.fit_response import fit
from ddz.env.types import ActionKind, Phase
from ddz.nn.model import Model, load_arch_config
from ddz.search import deadline
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.defense import (compare_replies, critical_replies, critical_response, gap_scale,
                                is_defensive, stress_support)
from ddz.search.rollout import run_rollout_batch


SHORT = (9223372037032776183, [0, 1, 1, 1, 1, 0, 0, 13, 1, 0, 1, 1, 0,
                               0, 3, 8, 0, 0, 61, 0, 0, 24, 0, 0, 2])
JOKER = (9223372037031776033, [1, 1, 0, 1, 0, 1, 1, 55, 0, 0, 39, 2, 0, 0,
                               3, 3, 0, 1, 1, 0, 1, 0, 0, 3, 1, 0, 1, 0])


def test_critical_uses_public_counts_and_recalls_pass_and_strong_cover():
    for case in (SHORT, JOKER):
        env = replay(*case)
        v = env.observe(env.landlord)
        actions = list(env.legal(env.landlord))
        actions[0], actions[1] = actions[1], actions[0]
        assert critical_response(v, actions)
        assert critical_replies(v, actions, 0) == ([0, 1, 5] if case == SHORT else [0, 1])
        v = replace(v, public=v.public.copy(), cards=v.cards.copy())
        if case == SHORT:
            v.public[25] = 3
        else:
            v.cards[6] = np.minimum(v.cards[6], 3)
        assert not critical_response(v, actions)
        assert critical_replies(v, actions, 0) == []


class BombFirst:
    cfg = SimpleNamespace(uses_gru=False)

    def act_logits(self, obs, csr, **kwargs):
        return 100.*(csr.rec[:, 15] == ActionKind.BOMB) + csr.rec[:, 18].float()


def test_rollout_counts_only_direct_counter_and_preserves_scores():
    env = replay(*JOKER)
    v, legal = env.observe(env.landlord), env.legal(env.landlord)
    matrix = np.stack([a.to_numpy() for a in legal])
    hands = env.training_state(env.landlord).private
    worlds = np.stack([hands, hands.copy()])
    # Move the 6 bomb from downstream to upstream; both can overtake BJ.
    worlds[1, 0, 3], worlds[1, 1, 3] = 0, 4
    worlds[1, 0, 5:7], worlds[1, 1, 5:7] = 2, 0
    events = np.empty((2, 3), bool)
    scores = []
    for buf in (events, None):
        ok, result = run_rollout_batch(v, matrix, worlds, BombFirst(), torch.device('cpu'), 123,
                                       _ddz_search_cpp.steady_clock_ns()+5_000_000_000,
                                       temperature=0., num_threads=1, counter_bomb=buf)
        assert ok
        scores.append(result)
    np.testing.assert_array_equal(*scores)
    # After PASS a farmer leads a bomb. It did not directly overtake us.
    assert events.tolist() == [[False, True, True], [False, True, True]]


def test_no_double_count_or_charge_for_winning_counter_and_no_single_outlier():
    scores = np.array([[-32, 16], [16, 16], [16, 16], [16, 16]])
    early = np.zeros_like(scores, bool)
    early[0, 0] = True
    counter = early.copy()
    counter[1, 1] = True
    report, robust = compare_replies(scores, early, counter, .75, 1, True)
    assert report.exposed_loss == (8., 0.) and report.calibrated_gain == pytest.approx(9.6)
    assert report.adjustment == -4. and not robust
    assert not stress_support(np.tile([16, -16], (10, 1)), report)
    assert stress_support(np.tile([16, 16], (10, 1)), report)
    assert not stress_support(np.tile([16, 16], (10, 1)), None)


def policy(monkeypatch, legal):
    cfg = replace(load_search_profile('landlord6'), batch_worlds=4, max_worlds=10,
                  opening_worlds=14, uniform_belief=True)
    sp = SearchPolicy(Model(load_arch_config('small_v1')).export_policy(), cfg, device='cpu')
    logits = np.zeros(len(legal))
    logits[1] = 8
    monkeypatch.setattr(sp, '_root_forward', lambda *_: (logits, np.zeros((15, 3))))
    return sp


@pytest.mark.parametrize('case', [SHORT, JOKER])
@pytest.mark.parametrize('abort', [True, False])
def test_prior_ahead_still_checks_safety_and_never_publishes_partial_switch(
        monkeypatch, capsys, case, abort):
    env = replay(*case)
    v, legal = env.observe(env.landlord), env.legal(env.landlord)
    sp = policy(monkeypatch, legal)
    calls = []

    def simulate(view, matrix, worlds, *args, **kw):
        calls.append(len(worlds))
        scores = np.full((len(worlds), len(matrix)), -16)
        if len(calls) == 1:
            scores[:, 0] = 16
            return True, scores
        kw['early_loss'].fill(False)
        kw['counter_bomb'].fill(False)
        kw['early_loss' if case == SHORT else 'counter_bomb'][:, 0] = True
        scores[:, matrix[:, 16] == (11 if case == SHORT else 15)] = 16
        return not abort, scores

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    progress = []
    d = sp.analyze(v, legal, on_progress=progress.append)
    assert calls == [8, 20] and all(x.action == legal[1] for x in progress)
    if abort:
        assert d.action == legal[1] and d.mode == 'fallback_policy' and d.defense_report is None
    else:
        assert d.action == legal[5 if case == SHORT else 0] and d.worlds_completed == 28
        assert d.defense_report.calibrated_gain == 32
        _print_advice(None, v, d, show_belief=False)
        assert '直接反炸' in capsys.readouterr().out


def test_farmers_auction_and_low_stakes_unchanged(monkeypatch):
    env = replay(*JOKER)
    v, legal = env.observe(env.landlord), env.legal(env.landlord)
    sp = policy(monkeypatch, legal)
    for rel in (1, 2):
        pub = v.public.copy()
        pub[15], pub[15+rel] = 0, 1
        d = sp.analyze(replace(v, public=pub), legal)
        assert d.mode == 'policy_only' and d.action == legal[1] and d.defense_report is None
    for phase in (Phase.CALL, Phase.ROB, Phase.DOUBLE):
        assert sp.analyze(replace(v, phase=phase), legal).mode == 'bid_policy'
    pub = v.public.copy()
    pub[35:38] = 0
    monkeypatch.setattr(deadline, 'run_rollout_batch', lambda v, m, w, *args, **kw:
                        (True, np.ones((len(w), len(m)))))
    d = sp.analyze(replace(v, public=pub), legal)
    assert d.worlds_completed == 4 and not d.defense_report


def test_response_calibration_normalizes_doubles_and_refuses_duplicate_deals(tmp_path):
    rows = [dict(seed=s, prefix=p, group='response', landlord4=dict(predicted=[0, x]),
                 actual=[0, y]) for (s, p), x, y in [(SHORT, 16, 16), (JOKER, 48, 24)]]
    path = tmp_path/'cases'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert fit([path])['response_gap_scale'] == .75
    with pytest.raises(ValueError, match='Repeated'):
        fit([path, path])
    with pytest.raises(ValueError, match='calibration'):
        replace(load_search_profile('landlord6'), response_gap_scale=np.nan)


def test_doubling_the_stake_never_earns_a_discount_for_avoiding_counters():
    env = replay(*JOKER)
    v, legal = env.observe(env.landlord), env.legal(env.landlord)
    assert is_defensive(v.cards[0], legal[0])
    assert not is_defensive(v.cards[0], legal[2])
    scores = np.array([[-96, 16], [16, 16], [16, 16], [16, 32]])
    early = np.zeros_like(scores, bool)
    counter = early.copy()
    counter[0, 0] = True
    report, _ = compare_replies(scores, early, counter, .75, 1, False)
    assert report.adjustment == 0.
    assert not stress_support(np.tile([16, 16], (10, 1)), report)
    assert gap_scale(32., 0., .75) == 1.
    assert gap_scale(0., 10., .75) == .75
    assert gap_scale(-12., 6., .75) == gap_scale(12., 6., .75)

@pytest.mark.parametrize('abort', [True, False])
def test_stress_loss_or_timeout_blocks_an_otherwise_profitable_cover(monkeypatch, abort):
    env = replay(*SHORT)
    v, legal = env.observe(env.landlord), env.legal(env.landlord)
    sp = policy(monkeypatch, legal)
    sp.opponent = object()
    posterior = SimpleNamespace(sample=lambda n, seed: SimpleNamespace(
        feasible=True, worlds=np.zeros((n, 3, 15), np.uint8)))
    monkeypatch.setattr(deadline, 'infer_hands', lambda *_: posterior)
    calls = []

    def simulate(view, matrix, worlds, *args, **kw):
        calls.append(len(worlds))
        scores = np.full((len(worlds), len(matrix)), -16)
        if len(calls) == 3:
            assert kw['farmer_temperature'] == 1.
            scores[:, 0] = 16
            return not abort, scores
        if 'early_loss' in kw:
            kw['early_loss'].fill(False)
            kw['early_loss'][:, 0] = True
            kw['counter_bomb'].fill(False)
        scores[:, matrix[:, 16] == 11] = 16
        return True, scores

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    d = sp.analyze(v, legal)
    assert not d.switched_from_prior and d.action == legal[1]
    assert calls == [8, 20, 12]
    if abort:
        assert d.mode == 'fallback_policy' and d.discarded_batches == 1
    else:
        assert d.stress_gain == -32. and d.stress_worlds == 12
