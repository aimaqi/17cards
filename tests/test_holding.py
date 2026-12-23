from itertools import product
from math import comb

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.combine_team import compose
from ddz.cli.cooperation_data import RULE, collect
from ddz.nn.cooperation import PairNet
from ddz.nn.farmers import TeamPolicy
from ddz.nn.holding import Holdings, both_seats
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import load_policy
from ddz.train.checkpoint import save_policy_only
from ddz.train.cooperation import examples, loss, predict


def test_conditional_deal_mass_matches_exhaustive_assignments():
    rng = np.random.default_rng(112)
    model = Holdings()
    n = 24
    unknown = np.zeros((n, 15), dtype=np.int64)
    known = np.zeros_like(unknown)
    for i in range(n):
        unknown[i, rng.choice(15, 5, replace=False)] = rng.integers(1, 5, 5)
        unknown[i, 13:] = unknown[i, 13:].clip(0, 1)
        known[i] = rng.binomial(unknown[i], .24)
    sizes = rng.integers(known.sum(1), unknown.sum(1)+1)
    shift = rng.normal(0., 2., size=(n, 15, 5)).astype('float32')
    prob = model.distribute(*map(torch.from_numpy, (shift, unknown, known, sizes)))
    correction = np.exp(3*np.tanh(shift.astype(float)/3))
    for i in range(n):
        expected = np.zeros((15, 5))
        for x in product(*(range(a, b+1) for a, b in zip(known[i], unknown[i]))):
            if sum(x) != sizes[i]:
                continue
            mass = np.prod([comb(int(u-l), int(k-l))*f[k]
                            for u, l, k, f in zip(unknown[i], known[i], x, correction[i])])
            expected[np.arange(15), x] += mass
        expected /= expected.sum(1, keepdims=True)
        np.testing.assert_allclose(prob[i].numpy(), expected, atol=2e-6, rtol=1e-5)
    both = both_seats(prob, torch.from_numpy(unknown))
    np.testing.assert_allclose(both.sum((1, 3)).numpy(), unknown, atol=1.e-5)
    np.testing.assert_allclose(both[:, 0].sum((1, 2)).numpy(), sizes, atol=1.e-5)


def test_extreme_predictions_stay_finite_and_respect_20_card_landlord():
    unseen = torch.tensor([[4]*9+[1]+[0]*5]*4)
    known = torch.zeros_like(unseen)
    known[:, 0] = 3
    delta = torch.tensor([-50., 50., -2., 2.]).view(4, 1, 1).expand(4, 15, 5).requires_grad_()
    p = Holdings().distribute(delta, unseen, known, torch.full((4,), 20))
    assert (p[:, 0, :3] == 0).all() and torch.allclose(p.sum(2), torch.ones(4, 15))
    assert torch.allclose((p*torch.arange(5)).sum((1, 2)), torch.full((4,), 20.))
    (p.square().sum()).backward()
    assert torch.isfinite(delta.grad).all()


@pytest.mark.parametrize('landlord', (True, False))
def test_conditional_scorer_private_labels_and_checkpoint(tmp_path, landlord):
    torch.manual_seed(789)
    torch.set_num_threads(1)
    base = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    data = collect(_ddz_cpp.EnvPool(2, 8, False), base, 'cpu', None, 'self', 'fixed',
                   50, 16, 4, landlord=landlord)
    b = examples(data, landlord)
    net = PairNet(base.cfg.trunk_dim, plans=True, conditional=True, landlord=landlord).eval()
    y = predict(net, b)
    p = y[-1]
    assert (p.gather(2, b['hand'].long().unsqueeze(-1)) > 0).all()
    assert torch.allclose((p*torch.arange(5)).sum((1, 2)), b['hand'].sum(1).float())
    for x, t in zip(y, predict(net, dict(b, hand=b['hand'].flip(1)))):
        assert torch.equal(x, t)
    cost, _ = loss(net, b)
    cost.backward()
    assert torch.isfinite(cost) and net.belief.out.weight.grad.norm() > 0
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
    team = (compose(base, landlord_pair=net, landlord_margins=[.1]*3) if landlord
            else compose(base, pair=net, margins=[.1]*6))
    path = tmp_path/'deployed.pt'
    save_policy_only(path, team, RULE, 139533, 200)
    actor, _ = load_policy(path, torch.device('cpu'))
    head = actor.landlord_pair if landlord else actor.pair
    assert head.conditional
    assert all(torch.equal(x,t) for x,t in zip(y, predict(head, b)))
