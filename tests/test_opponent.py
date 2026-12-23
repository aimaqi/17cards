"""P4-4 conditioned rank counts, isolation and high-stakes decision rules."""
from dataclasses import replace
import itertools

import numpy as np
import pytest
import torch

from ddz.cli.bench_search import replay
from ddz.env.types import Phase
from ddz.nn.model import Model, load_arch_config
from ddz.nn.opponent import OpponentModel, base_scores, evidence, joint_loss, log_partition
from ddz.search import deadline
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.landlord import initiative_penalty
from ddz.search.opponent import FarmerHands, infer_hands
from ddz.search.sampler import enumerate_worlds, joint_nll, summarize_belief


def case():
    env = replay(9223372037009776286, [1, 0, 1, 1, 1, 1, 0, 11, 2, 0, 1, 0, 0, 9, 1, 0,
                                       0, 1, 2, 2, 1, 0, 1, 0, 0, 2, 2, 2, 1, 0, 0])
    return env.observe(env.landlord), env.legal(env.landlord)


def small_case():
    v, _ = case()
    v = replace(v, public=v.public.copy(), cards=v.cards.copy())
    v.cards[6] = 0
    v.cards[6, [0, 3, 13, 14]] = [4, 2, 1, 1]
    v.public[24:26] = [3, 5]
    return v


def test_zero_correction_matches_native_enumeration_and_private_label_loss():
    v = small_case()
    beta = np.random.default_rng(23).normal(size=(15, 3)).astype(np.float32)
    native = enumerate_worlds(v, beta, max_worlds=128, tau_b=.9)
    assert native.complete and len(native.worlds) > 1
    posterior = infer_hands(OpponentModel(), v, beta, .9)
    assert np.allclose(posterior.probabilities(native.worlds), native.probs, atol=1e-6)
    w = native.worlds[0]
    base = base_scores(torch.tensor(v.cards[6])[None], torch.tensor(beta)[None], .9)
    loss = joint_loss(base, torch.tensor(w[:1]))
    assert float(loss) == pytest.approx(joint_nll(v, w, beta, .9), abs=1e-5)


def test_allocation_mass_and_marginals_match_brute_force():
    v = small_case()
    all_down = np.array([a for a in itertools.product(*(range(int(n)+1) for n in v.cards[6]))
                         if sum(a) == 3])
    x = torch.randn(1, 15, 5, dtype=torch.float64, requires_grad=True)
    scores = x.masked_fill(torch.arange(5) > torch.tensor(v.cards[6])[:, None], -1e8)
    z = log_partition(scores, torch.tensor([3]))
    mass = x[0, torch.arange(15), torch.tensor(all_down)].sum(1)
    torch.testing.assert_close(z[0], mass.logsumexp(0))
    probs, = torch.autograd.grad(z.sum(), x)
    target = (mass.softmax(0)[:, None, None] * torch.nn.functional.one_hot(
        torch.tensor(all_down), num_classes=5)).sum(0)
    torch.testing.assert_close(probs[0], target)
    p = FarmerHands.build(v, scores.detach()[0].numpy())
    sample = p.sample(8192, 12).worlds
    assert np.array_equal(sample, p.sample(8192, 12).worlds)
    assert (sample.sum(1) == v.cards[6]).all()
    assert (sample.sum(2) == [3, 5, 0]).all()
    assert np.max(abs((sample[:, 0, :, None] == np.arange(5)).mean(0)
                      - target.detach().numpy())) < .025


def test_history_padding_is_ignored_and_no_hidden_hands_needed():
    view, _ = case()
    beta = np.zeros((15, 3), np.float32)

    def encode(v):
        return evidence(*(torch.tensor(t)[None] for t in (v.cards, v.public, v.hist, v.mask, beta)))

    before = encode(view)
    padded = replace(view, hist=np.pad(view.hist, ((0, 3), (0, 0)), constant_values=2),
                     mask=np.pad(view.mask, (0, 3)))
    torch.testing.assert_close(encode(padded), before)
    altered = replace(view, hist=view.hist.copy())
    altered.hist[1, 15] = 18
    assert not torch.equal(encode(altered), before)
    with pytest.raises(ValueError):
        FarmerHands.build(replace(view, phase=Phase.CALL), np.zeros((15, 5)))
    invalid = replace(view, public=view.public.copy())
    invalid.public[24] -= 1
    with pytest.raises(ValueError):
        FarmerHands.build(invalid, np.zeros((15, 5)))


def test_counts_drive_advisor_estimates():
    view = small_case()
    scores = np.zeros((15, 5))
    scores[14, 1] = 50
    posterior = FarmerHands.build(view, scores)
    summary = summarize_belief(view, np.zeros((15, 3)), posterior=posterior)
    assert summary.rel1_p_bj == 1 and summary.rel2_p_bj == 0


def engine(tmp_path, monkeypatch, legal):
    path = tmp_path/'model.pt'
    torch.save(dict(schema='farmer_counts_v1', model=OpponentModel().state_dict()), path)
    profile = replace(load_search_profile('landlord4'), opponent_model=str(path), batch_worlds=4,
                      max_worlds=10, opening_worlds=14)
    sp = SearchPolicy(Model(load_arch_config('small_v1')).export_policy(), profile, device='cpu')
    monkeypatch.setattr(sp, '_root_forward', lambda *_: (-np.arange(len(legal)), np.zeros((15, 3))))
    return sp


@pytest.mark.parametrize('mode', ['gain', 'reverse', 'abort', 'loss_of_lead'])
def test_high_lead_stress_never_publishes_unconfirmed_gain(monkeypatch, tmp_path, mode):
    view, legal = case()
    sp = engine(tmp_path, monkeypatch, legal)
    calls, progress = [], []

    def simulate(view, matrix, worlds, *args, **kwargs):
        calls.append((len(worlds), kwargs.get('farmer_temperature')))
        a = np.full((len(worlds), len(matrix)), -20)
        a[:, 0], a[:, 1] = -16, -14
        if len(calls) == 2:
            kwargs['kept_lead'][:] = [True, mode != 'loss_of_lead']
        if len(calls) == 3:
            if mode == 'reverse':
                a[:, 1] = -22
            if mode == 'abort':
                return False, a
        return True, a

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    d = sp.analyze(view, legal, rng=np.random.default_rng(45), on_progress=progress.append)
    assert all(p.action == legal[0] for p in progress)
    assert d.switched_from_prior == (mode == 'gain') and d.posterior is not None
    assert calls[:2] == [(4, None), (10, None)]
    assert d.kept_rates[0] == 1
    if mode == 'loss_of_lead':
        assert len(calls) == 2 and d.control_penalty == 7
    else:
        assert calls[2:] == [(6, 1.)]
        if mode == 'abort':
            assert d.mode == 'fallback_policy' and d.discarded_batches == 1
        else:
            assert d.stress_worlds == 6 and d.stress_gain == (2 if mode == 'gain' else -6)


def test_profitable_handoffs_are_not_penalized():
    assert initiative_penalty(np.array([[2, 8], [-4, 2]]), np.array([[True, False]]*2)) == 0


def test_no_posterior_or_search_on_farmers_and_auction(tmp_path, monkeypatch):
    view, legal = case()
    sp = engine(tmp_path, monkeypatch, legal)
    monkeypatch.setattr(deadline, 'infer_hands', lambda *_: pytest.fail('opponent inference off role'))
    for seat in (1, 2):
        pub = view.public.copy()
        pub[15] = 0
        pub[15+seat] = 1
        d = sp.analyze(replace(view, public=pub), legal)
        assert d.mode == 'policy_only' and d.action == legal[0] and d.posterior is None
    assert sp.analyze(replace(view, phase=Phase.DOUBLE), legal).mode == 'bid_policy'


def test_invalid_public_counts_retain_prior(monkeypatch, tmp_path):
    view, legal = case()
    sp = engine(tmp_path, monkeypatch, legal)
    view = replace(view, public=view.public.copy())
    view.public[24] -= 1
    d = sp.analyze(view, legal)
    assert d.mode == 'fallback_policy' and d.action == legal[0] and d.posterior is None
