import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli import recommended
from ddz.cli.combine_team import compose
from ddz.cli.bench_cooperation import propose
from ddz.eval.assets import digest
from ddz.nn.auction import AuctionNet
from ddz.nn.cooperation import PairNet
from ddz.nn.farmers import TeamPolicy
from ddz.nn.model import load_arch_config, Model
from ddz.train.arena import load_policy, greedy
from ddz.train.checkpoint import save_policy_only

RULE = 'classic_rob_v1'


def fixture():
    torch.manual_seed(222)
    torch.set_num_threads(1)
    cfg = load_arch_config('small_v1')
    return (TeamPolicy(Model(cfg).export_policy()).eval(),
            AuctionNet(cfg.trunk_dim, plans=True).eval(), PairNet(cfg.trunk_dim, plans=True).eval())


@pytest.mark.parametrize('include_bids', [True, False])
def test_packaged_policy_uses_only_approved_changes(tmp_path, include_bids):
    base, bid, pair = fixture()
    if not include_bids:
        bid = None
    margin = .0
    mixed = compose(base, bid, [1.]*5, pair=pair, margins=[margin]*6)
    path = tmp_path/'mixed.pt'
    save_policy_only(path, mixed, RULE, 139533, 23)
    actor, _ = load_policy(path, torch.device('cpu'))
    assert actor.pair.plans and (actor.auction is not None) == include_bids
    assert all(torch.equal(v, actor.state_dict()[k]) for k, v in base.state_dict().items())
    pool = _ddz_cpp.EnvPool(4, 8, False)
    # Identical auction and doubles, then a full match exercising both seats.
    pool.reset_prefixes([_ddz_cpp.EpisodeSpec(i, 3400+i, RULE, [0]*3) for i in range(32)],
                        [[1, 0, 0, 0, 0, 0]]*32)
    changes = 0
    while not pool.is_done():
        b, = pool.gather_batches(True, 16)
        idx, score, eligible = propose(base, pair, b, 'cpu')
        use = eligible & (score > margin)
        expected = np.where(use, idx[:, 1], idx[:, 0])
        actual = greedy(actor, b, 'cpu', False, False)
        assert np.array_equal(expected, actual)
        assert not (use & (b['public'][:, 15] == 1)).any()
        changes += int(use.sum())
        pool.step_batches(b['slot_ids'], b['seats'], actual, np.zeros(len(actual), np.float32))
    assert changes > 0


def test_recommended_integrity_and_fallback(tmp_path, monkeypatch, capsys):
    base, bid, pair = fixture()
    root = tmp_path
    folder = root/recommended.HOME
    folder.mkdir(parents=True)
    base_path = root/recommended.BASE
    save_policy_only(base_path, base, RULE, 139533, 10)
    monkeypatch.setattr(recommended, 'BASE_HASH', digest(base_path))
    candidate = compose(base, bid, [1.]*5, pair=pair, margins=[.2]*6)
    source = root/'candidate.pt'
    save_policy_only(source, candidate, RULE, 139533, 50)
    monkeypatch.setattr(recommended, 'check_trial', lambda path, mode, key: dict(mode=mode))
    with pytest.raises(ValueError, match='shared-bid'):
        recommended.publish(source, 'free', root=root)
    assert not (folder/'active.json').exists()
    recommended.publish(source, 'free', 'shared', root=root)
    cpu = torch.device('cpu')
    actor, label = recommended.load_recommended(cpu, root)
    assert actor.pair.plans and digest(source)[:10] in label
    key = json.loads((folder/'active.json').read_text())['policies'][0]
    recommended.model_path(folder, key).write_bytes(b'truncated')
    actor, label = recommended.load_recommended(cpu, root)
    assert 'P5 原冠军' in label and '提示' in capsys.readouterr().out
    base_path.write_bytes(b'broken')
    with pytest.raises(FileNotFoundError, match='校验'):
        recommended.load_recommended(cpu, root)
    with pytest.raises(ValueError, match='identifier'):
        recommended.model_path(folder, '../elsewhere')


def test_chain_release_requires_matching_closing_engine(tmp_path, monkeypatch):
    from ddz import _ddz_search_cpp
    base, _, _ = fixture()
    source = tmp_path/'candidate.pt'
    save_policy_only(tmp_path/recommended.BASE, base, RULE, 139533, 10)
    monkeypatch.setattr(recommended, 'BASE_HASH', digest(tmp_path/recommended.BASE))
    actor = compose(base, certified_close=True, recapture=True, landlord_chain=2)
    save_policy_only(source, actor, RULE, 139533, 10)
    binary = digest(Path(_ddz_search_cpp.__file__))
    monkeypatch.setattr(recommended, 'check_trial', lambda path, mode, key: dict(closing_sha256=path))
    with pytest.raises(ValueError, match='closing engine'):
        recommended.publish(source, 'old', binary, root=tmp_path)
    assert not (tmp_path/recommended.HOME/'active.json').exists()
    recommended.publish(source, binary, binary, root=tmp_path)
    assert recommended.load_recommended(torch.device('cpu'), tmp_path)[0].landlord_chain == 2
    from ddz.nn.closing import implementation_digest
    actor.landlord_chain = 6
    save_policy_only(source, actor, RULE, 139533, 10)
    with pytest.raises(ValueError, match='rocket planner'):
        recommended.publish(source, binary, binary, root=tmp_path)
    monkeypatch.setattr(recommended, 'check_trial', lambda path, mode, key:
                        dict(closing_sha256=binary, rocket_sha256=implementation_digest(6)))
    recommended.publish(source, binary, binary, root=tmp_path)
    deployed, label = recommended.load_recommended(torch.device('cpu'), tmp_path)
    assert deployed.landlord_chain == 6 and '高倍夺权' in label


def test_both_play_models_separate_and_reproduce_predictions(tmp_path):
    base, _, pair = fixture()
    lord = PairNet(base.cfg.trunk_dim, plans=True, landlord=True).eval()
    with pytest.raises(ValueError, match='role'):
        compose(base, pair=lord, margins=[.2]*6)
    with pytest.raises(ValueError, match='role'):
        compose(base, landlord_pair=pair, landlord_margins=[.2]*3)
    with pytest.raises(ValueError, match='margin'):
        compose(base, landlord_pair=lord, landlord_margins=[.2, float('nan'), .1])
    combo = compose(base, pair=pair, margins=[0.]*6, landlord_pair=lord, landlord_margins=[0.]*3)
    path = tmp_path/'triple.pt'
    save_policy_only(path, combo, RULE, 139533, 23)
    actor, _ = load_policy(path, torch.device('cpu'))
    assert actor.landlord_pair.landlord and actor.landlord_pair.plans and not actor.pair.landlord
    pool = _ddz_cpp.EnvPool(4, 8, False)
    pool.reset_generation([_ddz_cpp.EpisodeSpec(i, 6000+i, RULE, [0]*3) for i in range(32)])
    changes = np.zeros(2, dtype=int)
    while not pool.is_done():
        b, = pool.gather_batches(True, 16)
        expected = greedy(base, b, 'cpu', False, False)
        for i, net in enumerate((pair, lord)):
            idx, score, eligible = propose(base, net, b, 'cpu')
            assert (b['public'][eligible, 15] == i).all() and b['public'][eligible, 3].all()
            use = eligible & (score > 0)
            expected[use] = idx[use, 1]
            changes[i] += use.sum()
        actual = greedy(actor, b, 'cpu', False, False)
        assert np.array_equal(actual, expected)
        pool.step_batches(b['slot_ids'], b['seats'], actual, np.zeros(len(actual), np.float32))
    assert min(changes) > 0


@pytest.mark.parametrize('field, value', [('mode', 'shared'), ('search', True), ('precision', 'bf16'),
                                           ('bid_controller', 'both fixed H>=4/6/7'),
                                           ('matmul_precision', 'high'),
                                           ('A', {'sha256':'ok', 'finish_guard_sha256': 'changed'}),
                                           ('num_seeds', 30), ('resamples', 4), ('A', {'sha256': 'xx'}),
                                           ('scores', {'ci95': [-.1, .4]}),
                                           ('seat_changes', {'farmer_up': {'ci95': [-.3, -.1]}})])
def test_release_rejects_weak_or_mismatched_evidence(field, value, monkeypatch):
    from ddz.cli import arena
    meta = dict(mode='free', precision='fp32', matmul_precision='highest', search=False, play_controller='per-seat',
                rule={'rule_id': RULE}, bid_controller='per-seat', A={'sha256': 'ok'}, B={'sha256': recommended.BASE_HASH},
                num_seeds=10000, resamples=5000, scores={'ci95': [.1, .4]}, seat_changes={})
    meta[field] = value
    monkeypatch.setattr(arena, 'read_scores', lambda _: (meta, [], None))
    with pytest.raises(ValueError, match='promotion'):
        recommended.check_trial(None, 'free', 'ok')


def test_advisor_matches_batched_policy_across_complete_deals():
    from ddz.cli.check_advisor import check
    from ddz.train.arena import DEV_BASE
    base, bid, pair = fixture()
    team = compose(base, bid, [1.]*5, pair=pair, margins=[0.]*6, certified_close=True)
    result = check(team, 'cpu', range(DEV_BASE+1110, DEV_BASE+1118))
    assert not result['mismatches'] and result['phases']['double'] == 8 and result['choices'] > 8
