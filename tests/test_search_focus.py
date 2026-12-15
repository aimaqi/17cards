"""Role-specific budgets must preserve the ordinary policy and complete-batch rules."""
from dataclasses import replace

import numpy as np
import pytest

from ddz.cli.advisor import _print_advice
from ddz.cli.bench_search import replay
from ddz.env.types import ActionKind
from ddz.nn.model import Model, load_arch_config
from ddz.search import deadline
from ddz.search.deadline import SearchPolicy, load_search_profile


def case(opening):
    if opening:
        env = replay(9223372036929775830, [0, 1, 0, 0, 0, 0])
    else:
        env = replay(9223372036929775817, [0, 1, 1, 1, 0, 0, 0, 39, 0, 0, 0, 3])
    seat, = env.pending()
    return env.observe(seat), env.legal(seat)


def engine(monkeypatch, logits):
    cfg = replace(load_search_profile('focus3'), batch_worlds=4, max_worlds=7,
                  opening_worlds=11, partner_worlds=11)
    sp = SearchPolicy(Model(load_arch_config('small_v1')).export_policy(), cfg, device='cpu')
    monkeypatch.setattr(sp, '_root_forward', lambda *_: (logits, np.zeros((15, 3), np.float32)))
    return sp


def test_role_budget_uses_relative_owner_and_first_turn_only():
    view, legal = case(True)
    profile = load_search_profile('focus3')
    choose = deadline._rollout_budget
    assert choose(view, len(legal), profile) == ('opening', 24, 256)
    assert choose(view, 12, profile) == ('', 12, 128)
    assert choose(view, len(legal), load_search_profile('adaptive3')) == ('', 12, 128)
    view = replace(view, public=view.public.copy())
    view.public[26] = 1
    assert choose(view, len(legal), profile) == ('', 12, 128)
    for landlord in range(3):
        for owner in range(4):
            pub = view.public.copy()
            pub[15:23] = 0
            pub[15+landlord] = pub[19+owner] = 1
            out = choose(replace(view, public=pub), 16, profile)
            if (landlord, owner) in ((1, 2), (2, 1)):
                assert out == ('partner', 12, 384)
            else:
                assert out == ('', 12, 128)


def test_opening_includes_low_prior_triple_and_stops_when_decisive(monkeypatch):
    view, legal = case(True)
    assert len(legal) == 52 and legal[31].kind == ActionKind.TRIPLE_SINGLE
    logits = -np.arange(len(legal), dtype=float)
    logits[31] = -19.5
    sp = engine(monkeypatch, logits)
    def simulate(view, candidates, worlds, *args, **kwargs):
        assert len(candidates) == 24
        win = (candidates == legal[31].to_numpy()).all(axis=1)
        return True, np.tile(win.astype(int), (len(worlds), 1))
    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    out = sp.analyze(view, legal)
    assert out.focus == 'opening' and out.action == legal[31]
    assert out.worlds_completed == 7 and out.batches_completed == 2


@pytest.mark.parametrize('abort', [False, True])
def test_close_partner_decision_uses_fresh_batch_or_falls_back(monkeypatch, capsys, abort):
    view, legal = case(False)
    assert legal[0].kind == ActionKind.PASS
    sp = engine(monkeypatch, np.arange(len(legal), dtype=float))
    calls, progress = [], []
    def simulate(view, candidates, worlds, *args, **kwargs):
        calls.append(len(worlds))
        scores = np.full((len(worlds), len(candidates)), -5)
        scores[:, 0] = 0
        # The root prior takes over. PASS is competitive on the first seven draws.
        give = (candidates == legal[0].to_numpy()).all(axis=1)
        scores[:, give] = 6 if len(calls) == 3 else np.resize([1, -1], len(worlds))[:, None]
        return not (abort and len(calls) == 3), scores
    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    out = sp.analyze(view, legal, on_progress=progress.append)
    assert calls == [4, 3, 4] and out.focus == 'partner'
    assert progress[-1].worlds_completed == 7 and progress[-1].action == legal[-1]
    assert out.action == (legal[-1] if abort else legal[0])
    assert out.discarded_batches == int(abort)
    assert out.worlds_completed == (7 if abort else 11)
    _print_advice(None, view, out, show_belief=False)
    text = capsys.readouterr().out
    assert '让牌' in text and '接牌' in text


def test_matching_scores_do_not_require_more_worlds():
    assert not deadline._needs_refinement(np.array([[1, 1], [-8, -8]]), 1, 2)
    assert deadline._needs_refinement(np.array([[1, -1], [-8, 8]]), 1, 2)
    p = load_search_profile('focus3')
    for options in (dict(opening_width=4), dict(partner_worlds=-1),
                    dict(opening_worlds=20), dict(refine_se=float('nan'))):
        with pytest.raises(ValueError):
            replace(p, **options)
