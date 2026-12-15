from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from ddz.nn.model import Model, load_arch_config
from ddz.train.checkpoint import load_checkpoint, save_checkpoint, save_policy_only
from ddz.train.collector import Collector
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner, LearnerConfig

RULE = "classic_rob_v1"


def components():
    cfg = replace(load_arch_config("small_v1"), history_id="gru64_full")
    learner = Learner(Model(cfg), LearnerConfig(ppo_epochs=1, minibatch_states=128), "cpu")
    collector = Collector(2, 4, False, "cpu")
    pool = LeaguePool("cpu", seed=88, max_recent_anchors=3, snapshot_interval=2)
    return learner, collector, pool


def test_same_seat_masks_and_long_schedule(tmp_path):
    learner, _, base = components()
    for i in (10, 12, 14, 16, 18):
        base.add_anchor(learner.publish(), i)
    _, _, pool = components()
    pool.load_state_dict(base.state_dict(), learner.publish())
    pool.enable_long(interval=4, capacity=4)
    for g in (4, 6, 8):
        file = tmp_path / f"gen{g}.pt"
        pol = learner.publish()
        save_policy_only(file, pol, RULE, g, 1000)
        pid = pool.import_opponent(file, pol, RULE, 19, challenger=g == 8)
        assert pool.import_opponent(file, pol, RULE, 19, challenger=g == 8) == pid
    recent = {a.policy_id for a in pool.recent_anchors}
    old = {a.policy_id for a in pool.milestones} - recent
    old.update((pool.challenger.policy_id, pool.initial_anchor.policy_id))
    counts, seen = Counter(), set()
    for g in range(60):
        ref, _ = base.build_generation_plan(150, RULE, g*150+1)
        plan, _ = pool.build_generation_plan(150, RULE, g*150+1)
        assert [e.seed for e in plan] == [e.seed for e in ref]
        active = {p for e in plan for p in e.seat_policy if p}
        assert len(active) == 2 and len(active & old) == len(active & recent) == 1
        seen.update(active)
        for e, b in zip(plan, ref):
            assert [bool(p) for p in e.seat_policy] == [bool(p) for p in b.seat_policy]
            frozen = [p for p in e.seat_policy if p]
            counts[len(frozen)] += 1
            assert len(set(frozen)) == len(frozen)
    assert seen == recent | old
    np.testing.assert_allclose([counts[i] / 9000 for i in range(3)], [.70, .20, .10], atol=.02)


def test_rolling_capacity_restore_and_no_duplicate_storage():
    learner, _, pool = components()
    with pytest.raises(ValueError, match="multiple"):
        pool.enable_long(3)
    pool.enable_long(4, 3)
    for g in range(0, 50, 2):
        pool.add_anchor(learner.publish(), g)
    assert len(pool.milestones) == 3
    assert [a.generation for a in (pool.milestones[0], pool.milestones[-1])] == [4, 48]
    state = pool.state_dict()
    assert len(state["anchors"]) == len({a[0] for a in state["anchors"]}) == 6
    _, _, other = components()
    other.load_state_dict(state, learner.publish())
    assert other.describe() == pool.describe()
    assert other.milestones[-1] is other.recent_anchors[-1]
    assert all(not p.requires_grad for e in other.milestones for p in e.policy.parameters())
    with pytest.raises(ValueError, match="configuration"):
        other.enable_long(8)
    with pytest.raises(ValueError, match="references"):
        other.load_state_dict({**state, "milestone_ids": [9999]}, learner.publish())


def test_checkpoint_inherits_sampling_and_milestones_without_source_files(tmp_path):
    learner, collector, pool = components()
    for g in range(30, 38, 2):
        pool.add_anchor(learner.publish(), g)
    old = tmp_path / "v13.pt"
    save_checkpoint(old, learner, RULE, 36, 101, 3000, 100, 8, collector=collector, league=pool)
    data = torch.load(old, weights_only=True)
    data["schema"] = "ddz_ckpt_v1.3"
    del data["sampler"]
    for key in ("initial_id", "long_rng", "interval", "capacity", "milestone_ids", "challenger_id", "versions"):
        del data["league"][key]
    torch.save(data, old)
    learner, collector, pool = components()
    load_checkpoint(old, learner, collector=collector, league=pool)
    assert pool.milestone_interval == 0 and not any(collector.sampling_options().values())
    pool.enable_long(10, 4)
    collector.configure_sampling(dict(skip_forced=True, incremental_gru=True, cuda_graphs=False), True)
    archive = tmp_path / "policy.pt"
    pol = learner.publish()
    save_policy_only(archive, pol, RULE, 20, 777)
    policy = torch.load(archive, weights_only=True)
    del policy["rule_spec"]
    torch.save(policy, archive)
    pool.import_opponent(archive, pol, RULE, 36)
    archive.unlink()
    assert pool.milestones[0].legacy_rule
    saved = tmp_path / "v14.pt"
    save_checkpoint(saved, learner, RULE, 36, 101, 3000, 100, 8, collector=collector, league=pool)
    learner2, collector2, other = components()
    ck = load_checkpoint(saved, learner2, collector=collector2, league=other)
    assert ck["schema"] == "ddz_ckpt_v1.4"
    assert collector2.sampling_options() == collector.sampling_options()
    assert other.describe() == pool.describe()
    for i in range(6):
        plan1, _ = pool.build_generation_plan(12, RULE, 101+i*12)
        plan2, _ = other.build_generation_plan(12, RULE, 101+i*12)
        assert [(s.seed, s.seat_policy) for s in plan1] == [(s.seed, s.seat_policy) for s in plan2]
    b1, _ = collector.collect(plan1, pool.build_policy_map(learner.publish()))
    b2, _ = collector2.collect(plan2, other.build_policy_map(learner2.publish()))
    assert torch.equal(b1.picks, b2.picks) and torch.equal(b1.old_logp, b2.old_logp)
    assert torch.equal(b1.episode_ids, b2.episode_ids)


def test_reject_wrong_archive_metadata_and_nan(tmp_path):
    learner, _, pool = components()
    pool.enable_long()
    p = tmp_path / "model.pt"
    pol = learner.publish()
    save_policy_only(p, pol, RULE, 10, 400)
    state = torch.load(p, weights_only=True)
    for key, value in (("encoder_hash", None), ("arch_cfg", {}), ("rule_id", "dz_fixed_v1"),
                       ("rule_spec", {}), ("schema", "other"), ("generation", 36)):
        torch.save({**state, key: value}, p)
        with pytest.raises(ValueError):
            pool.import_opponent(p, pol, RULE, 36)
    next(iter(state["model"].values())).fill_(torch.nan)
    torch.save(state, p)
    with pytest.raises(ValueError, match="Non-finite"):
        pool.import_opponent(p, pol, RULE, 36)
    assert not pool.milestones


def test_outcome_orientation_counts_and_teammate_versions():
    learner, _, league = components()
    a = league.add_anchor(learner.publish(), 10)
    b = league.add_anchor(learner.publish(), 12)
    def ep(seats):
        return dict(landlord=2, reward=[-4, -2, 6], seat_policy=seats, liveness_fault=False)
    games = [ep([0, 0, 0]), ep([a, 0, 0]), ep([0, a, b]), ep([0, 0, b]), ep([a, b, 0])]
    result = league.outcomes(games, 13)
    assert result["frozen_seat_counts"] == [1, 2, 2]
    assert result["mixed_farmers"] == 3
    assert result["lineups"][1]["pids"] == (0, a, 0)
    assert result["lineups"][1]["score_sums"] == [6, -4, -2]
    roles = result["current_vs_frozen"]
    assert roles["landlord"] == dict(count=2, wins=2, score_sum=12)
    assert roles["solo_farmer_up"]["score_sum"] == -2
    assert roles["solo_farmer_down"]["score_sum"] == -4
    assert roles["farmer_pair"]["score_sum"] == -6
