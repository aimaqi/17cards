from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ddz.cli import distill_search
from ddz.cli.bench_search import policy_traces, positions
from ddz.cli.distill_search import confirmed, fit, training_seeds
from ddz.cli.tune_bids import adjust
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import DEV_BASE


def test_search_seed_partition_and_guard():
    seeds = training_seeds(0, 512)
    assert len(set(seeds)) == len(seeds)
    assert all(2**62 <= s < DEV_BASE for s in seeds)
    assert training_seeds(32, 8) == seeds[32:40]
    with pytest.raises(ValueError):
        training_seeds(-1, 5)
    assert confirmed([1., 2., 3., 2.])
    for x in ([0, 0], [-3, -1], [10, -1, -1, -1]):
        assert not confirmed(x)
    with pytest.raises(ValueError):
        confirmed([1., np.nan])


def test_label_requires_complete_search_matching_prior_and_fresh_scores(monkeypatch):
    legal = ['prior', 'candidate']
    row = dict(seed=123, picks=[1, 0])
    decision = SimpleNamespace(action='candidate', candidates=[SimpleNamespace(action='prior')],
                               mode='rollout', worlds_completed=64, switched_from_prior=True)
    teacher = SimpleNamespace(profile=SimpleNamespace(max_worlds=128), analyze=lambda *a, **k: decision)
    monkeypatch.setattr(distill_search, 'positions', lambda row: [(1, None, legal)])
    monkeypatch.setattr(distill_search, 'should_use_endgame', lambda view: False)
    checks = []

    def fresh(view, actions, moves, actor, profile, seed, batches):
        assert moves == legal and seed == 123 and batches == 1
        checks.append(seed)
        return np.full(256, -1. if len(checks) == 1 else 1.)

    monkeypatch.setattr(distill_search, 'paired_gaps', fresh)
    assert not distill_search.label(row, teacher)[2]['accepted']
    decision.worlds_completed = 128
    decision.candidates[0].action = 'candidate'
    assert not distill_search.label(row, teacher)[2]['accepted']
    assert not checks
    decision.candidates[0].action = 'prior'
    assert not distill_search.label(row, teacher)[2]['accepted']
    record = distill_search.label(row, teacher)[2]
    assert record['accepted'] and record['prefix'] == [1] and record['choice'] == 1
    assert len(checks) == 2


@pytest.mark.parametrize('stage,index', [('call', 1), ('rob', 3), ('double', 5)])
def test_calibration_changes_one_bid_output(stage, index):
    policy = Model(load_arch_config('small_v1')).export_policy()
    before = deepcopy(policy.state_dict())
    adjust(policy, stage, .75)
    for key, value in policy.state_dict().items():
        if key == 'bid_head.fc2.bias':
            before[key][index] += .75
        assert torch.equal(before[key], value)
    with pytest.raises(ValueError):
        adjust(policy, 'bad', 1.)


def test_distill_updates_only_play_on_verified_moves():
    torch.manual_seed(12)
    policy = Model(load_arch_config('small_v1')).export_policy()
    seeds = training_seeds(100, 3)
    examples = []
    for row in policy_traces(policy, torch.device('cpu'), seeds):
        pos, v, legal = next(positions(row))
        prior = row['picks'][pos]
        record = dict(accepted=False, choice=(prior+1)%len(legal), prior=prior)
        examples.append((v, legal, record))
    assert len(examples) == 3
    before = deepcopy(policy.state_dict())
    with pytest.raises(ValueError):
        fit(policy, examples, 'cpu', 1, 1e-5)
    examples[0][2]['accepted'] = True
    losses = fit(policy, examples, 'cpu', 2, 1e-5)
    assert len(losses) == 2 and np.isfinite(losses).all()
    updated = [k for k, value in policy.state_dict().items() if not torch.equal(before[k], value)]
    assert updated and all(k.startswith('play_head.') for k in updated)
