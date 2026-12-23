"""Outcome forks, feature isolation, teacher/student training and live decision gates."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.audit_payoff import audit
from ddz.cli.bench_search import replay
from ddz.cli.fit_payoff import distill, optimize, read, targets
from ddz.cli.response_data import collect, paired_labels
from ddz.env.types import Phase
from ddz.eval.assets import digest
from ddz.nn.farmers import TeamPolicy
from ddz.nn.model import Model, load_arch_config
from ddz.nn.response import actor_key, features, ResponseNet, restore, stake
from ddz.search import deadline
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.payoff import PayoffReport, cover_credit
from ddz.train.arena import DEV_BASE


def short():
    env = replay(9223372037032776183, [0, 1, 1, 1, 1, 0, 0, 13, 1, 0, 1, 1, 0,
                                      0, 3, 8, 0, 0, 61, 0, 0, 24, 0, 0, 2])
    return env.observe(env.landlord), env.legal(env.landlord)


def test_live_replays_match_both_supervised_columns_and_reject_dev_training(tmp_path):
    torch.manual_seed(21)
    actor = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    path = tmp_path/'0000.pt'
    log = path.with_suffix('.jsonl')
    pool = _ddz_cpp.EnvPool(2, 8, False)
    with log.open('x') as f:
        b = collect(pool, [DEV_BASE+i for i in range(16)], actor, torch.device('cpu'),
                    f, np.random.default_rng(321))
    assert b is not None and b['seed'][0].item() >= DEV_BASE
    torch.save(b, path)
    assert audit(path) == len(b['seed'])
    meta = dict(shards=[dict(sha256=digest(path), log=digest(log))])
    with pytest.raises(ValueError, match='Evaluation'):
        read(tmp_path, meta, 'cpu')
    first = json.loads(log.read_text().splitlines()[0])
    first['alternative']['picks'][0] ^= 1
    with pytest.raises(ValueError, match='Unmatched'):
        paired_labels(first['base'], first['alternative'], first['pos'], first['cover'])


def test_stake_and_swapped_action_order():
    view, _ = short()
    assert stake(torch.tensor(view.public[None])).item() == 16
    a = dict(seed=7, landlord=2, picks=[0, 1, 3], reward=[-8, -8, 16])
    b = dict(seed=7, landlord=2, picks=[0, 1, 0], reward=[16, 16, -32])
    assert paired_labels(a, b, 2, 3) == paired_labels(b, a, 2, 3) == [-32, 16]
    target = targets(torch.tensor([[1., 1.], [1., -1.], [-1., 1.]]))
    assert target[0, 2] == .5 and target[1, 2] < .5 < target[2, 2]


def test_teacher_targets_do_not_backpropagate_or_change_frozen_net():
    x = torch.randn(24, 8)
    teacher = ResponseNet(8, 256).eval()
    student = ResponseNet(8)
    before = actor_key(teacher), actor_key(student)
    soft = distill(teacher, x)
    assert not soft.requires_grad
    flags = torch.zeros(len(x), dtype=torch.bool)
    optimize(student, x, soft, flags, flags, torch.arange(16), 2, (torch.arange(16, 24), soft))
    assert actor_key(teacher) == before[0] and actor_key(student) != before[1]


def test_bounded_credit_refuses_added_loss():
    _, legal = short()
    report = PayoffReport(legal[1], -10., 8., .6, True)
    early = np.zeros((4, 2), bool)
    counter = early.copy()
    scores = np.array([[16, 16], [-16, 16], [16, -16], [16, 16]])
    assert cover_credit(report, legal[2], scores, early, counter) == 0
    assert cover_credit(report, legal[1], scores, early, counter) == 9
    counter[2, 1] = True
    assert cover_credit(report, legal[1], scores, early, counter) == 0
    assert cover_credit(replace(report, proposal=False), legal[1], scores, early, early) == 0


def engine(tmp_path, monkeypatch, view, legal):
    actor = Model(load_arch_config('small_v1')).export_policy()
    x = features(torch.zeros((1, actor.cfg.trunk_dim)), torch.tensor(view.cards[None]),
                 torch.tensor(view.public[None]), torch.tensor(legal[1].to_numpy()[None]),
                 torch.tensor([-1.]))
    model = ResponseNet(x.shape[1])
    with torch.no_grad():
        model.net[-1].weight.zero_()
        model.net[-1].bias[:] = torch.tensor([-1., 1., 2.])
    path = tmp_path/'student.pt'
    torch.save(dict(schema='ddz_response_v1', inputs=x.shape[1], model=model.state_dict(),
                    actor_key=actor_key(actor)), path)
    with pytest.raises(ValueError, match='paired'):
        restore(path, Model(load_arch_config('small_v1')).export_policy())
    cfg = replace(load_search_profile('landlord7'), payoff_model=str(path),
                  batch_worlds=4, max_worlds=10, opening_worlds=14)
    monkeypatch.setattr(deadline, 'load_opponent', lambda _: object())
    sp = SearchPolicy(actor, cfg, device='cpu')
    monkeypatch.setattr(sp, '_root_forward', lambda *_: (-np.arange(len(legal)), np.zeros((15, 3))))
    def hands(*args):
        return SimpleNamespace(sample=lambda n, seed: SimpleNamespace(
            feasible=True, worlds=np.zeros((n, 3, 15), np.uint8)))
    monkeypatch.setattr(deadline, 'infer_hands', hands)
    return sp


@pytest.mark.parametrize('mode', ['gain', 'stress_loss', 'abort', 'single_outlier'])
def test_student_reopens_pass_only_with_independent_checks(tmp_path, monkeypatch, mode):
    view, legal = short()
    sp = engine(tmp_path, monkeypatch, view, legal)
    calls, progress = [], []

    def simulate(v, matrix, worlds, *args, **kw):
        calls.append(len(worlds))
        scores = np.full((len(worlds), len(matrix)), -16)
        if len(calls) == 1:
            scores[:, 0] = 16
        elif len(calls) == 2:
            kw['early_loss'].fill(False)
            kw['counter_bomb'].fill(False)
            if mode == 'abort':
                return False, scores
            scores[:1 if mode == 'single_outlier' else 3, 1] = 16
        else:
            assert kw['farmer_temperature'] == 1.
            scores[:, 0 if mode == 'stress_loss' else 1] = 16
        return True, scores

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    d = sp.analyze(view, legal, on_progress=progress.append)
    assert d.payoff_report.proposal and d.payoff_report.cover == legal[1]
    assert all(r.action == legal[0] for r in progress)
    assert d.switched_from_prior == (mode == 'gain')
    assert calls == ([4, 10, 6] if mode in ('gain', 'stress_loss') else [4, 10])
    if mode == 'gain':
        assert d.candidates[1].j_score < 0 and d.payoff_report.credit > 0
    calls.clear()
    sp.payoff = None
    proposal = sp.analyze(view, legal)
    assert proposal.action == legal[0] and calls == [4]


def test_student_off_auction_farmers_leads_and_low_stakes(tmp_path, monkeypatch):
    view, legal = short()
    sp = engine(tmp_path, monkeypatch, view, legal)
    monkeypatch.setattr(deadline, 'predict', lambda *a: pytest.fail('unexpected student inference'))
    monkeypatch.setattr(deadline, 'run_rollout_batch', lambda v, m, w, *a, **k:
                        (True, np.ones((len(w), len(m)))))
    for rel in (1, 2):
        pub = view.public.copy()
        pub[15], pub[15+rel] = 0, 1
        assert sp.analyze(replace(view, public=pub), legal).mode == 'policy_only'
    for phase in (Phase.CALL, Phase.ROB, Phase.DOUBLE):
        assert sp.analyze(replace(view, phase=phase), legal).mode == 'bid_policy'
    for field in (22, 35):
        pub = view.public.copy()
        pub[field] = 1
        assert sp.analyze(replace(view, public=pub), legal).payoff_report is None
