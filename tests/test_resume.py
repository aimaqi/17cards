from __future__ import annotations

import json
from hashlib import sha256

import pytest
import torch

from ddz.bots import BaseBot
from ddz.env.env import Env
from ddz.nn.model import Model, load_arch_config
from ddz.train.checkpoint import load_checkpoint, save_checkpoint
from ddz.train.collector import Collector
from ddz.train.eval_fast import _play_one_match
from ddz.train.faults import LivenessFault
from ddz.train.league import LeaguePool, deal_seed
from ddz.train.learner import Learner, LearnerConfig, balanced_minibatches

RULE = "classic_rob_v1"


def runtime():
    cfg = LearnerConfig(ppo_epochs=1, minibatch_states=128, microbatch_max_states=53, kl_stop=1.0)
    learner = Learner(Model(load_arch_config("small_v1")), cfg, "cpu")
    collector = Collector(2, 2, False, "cpu")
    league = LeaguePool("cpu", max_recent_anchors=2, snapshot_interval=1)
    return learner, collector, league


def test_deal_seed_separate_from_legacy_and_league():
    pool = LeaguePool("cpu", seed=99)
    seeds = [deal_seed(99, i) for i in range(1, 100001)]
    assert len(set(seeds)) == len(seeds)
    assert min(seeds) >= 2**62 and max(seeds) < 2**63
    assert deal_seed(98, 1) != seeds[0]
    pool._rng.random(100)
    plan, _ = pool.build_generation_plan(16, RULE, 22)
    assert [s.seed for s in plan] == seeds[21:37]


def test_resume_three_generations_with_multithread_refill(tmp_path):
    torch.manual_seed(123)
    learner, collector, league = runtime()
    for g in range(3):
        league.add_anchor(learner.publish(), g)
    path = tmp_path / "ckpt.pt"

    def run_generation(generation, start):
        plan, end = league.build_generation_plan(8, RULE, start)
        batch, _ = collector.collect(plan, league.build_policy_map(learner.publish()), full_history=False)
        stats = learner.update(batch)
        league.add_anchor(learner.publish(), generation)
        return ([(p.seed, p.seat_policy) for p in plan], batch.picks.tolist(),
                batch.episode_ids.tolist(), stats.minibatch_kl, end)

    run_generation(3, 1)
    save_checkpoint(path, learner, RULE, 3, 9, 400, 8, 8, collector=collector, league=league)
    expected_random = torch.rand(4)
    expected = [run_generation(4+i, 9+8*i) for i in range(3)]
    expected_weights = learner.model.state_dict()
    learner, collector, league = runtime()
    load_checkpoint(path, learner, rule_id=RULE, collector=collector, league=league)
    assert torch.equal(torch.rand(4), expected_random)
    assert league.initial_anchor.generation == 0
    assert [a.generation for a in league.recent_anchors] == [2, 3]
    assert all(not p.requires_grad for a in league.recent_anchors for p in a.policy.parameters())
    assert [run_generation(4+i, 9+8*i) for i in range(3)] == expected
    for name, tensor in learner.model.state_dict().items():
        assert torch.equal(tensor, expected_weights[name])


def test_checkpoint_compatibility_and_migration(tmp_path):
    learner, collector, league = runtime()
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, learner, RULE, 10, 101, 4000, 100, 10, collector=collector, league=league)
    original = torch.load(path, weights_only=True)
    with pytest.raises(ValueError, match="rule_id"):
        load_checkpoint(path, learner, rule_id="dz_fixed_v1")
    for key in ("arch_cfg", "encoder_hash", "rule_spec"):
        torch.save({**original, key: None}, path)
        with pytest.raises(ValueError, match="mismatch"):
            load_checkpoint(path, learner, rule_id=RULE)
    for key in ("shuffle_rng", "league", "sample_rng", "sample_device", "rule_spec"):
        del original[key]
    torch.save({**original, "schema": "ddz_ckpt_v1.2"}, path)
    initial = collector.sample_gen.get_state()
    load_checkpoint(path, learner, collector=collector, league=league, rule_id=RULE)
    assert not torch.equal(initial, collector.sample_gen.get_state())
    assert [a.generation for a in league.recent_anchors] == [10]


def test_minibatches_and_kl_before_adamw():
    assert balanced_minibatches(40961, 2048) == [1951] * 11 + [1950] * 10
    for n in [1, 2047, 2048, 2049, 4096, 40961]:
        sizes = balanced_minibatches(n, 2048)
        assert sum(sizes) == n and min(sizes) > 0 and max(sizes) <= 2048
        assert max(sizes) - min(sizes) <= 1
    learner, collector, league = runtime()
    plan, _ = league.build_generation_plan(4, RULE, 1)
    batch, _ = collector.collect(plan, {0: learner.publish()}, full_history=False)
    stats = learner.update(batch)
    assert stats.updated_rows == sum(stats.minibatch_sizes) == batch.num_rows
    assert stats.completed_epochs == 1
    before = [p.detach().clone() for p in learner.model.parameters()]
    steps = [s["step"].item() for s in learner.optimizer.state.values()]
    batch.old_logp -= 4.0
    stopped = learner.update(batch)
    assert stopped.kl_early_stopped and stopped.minibatch_kl[0] > learner.cfg.kl_stop
    assert stopped.opt_steps == stopped.updated_rows == stopped.completed_epochs == 0
    assert [s["step"].item() for s in learner.optimizer.state.values()] == steps
    assert all(torch.equal(p, q) for p, q in zip(learner.model.parameters(), before))
    batch.num_liveness_faults = 1
    with pytest.raises(ValueError, match="liveness"):
        learner.update(batch)


class NeverCall(BaseBot):
    def act(self, view, legal):
        return legal[0]


def test_abort_on_redeal_limit_in_collection_and_fast_eval(tmp_path, monkeypatch):
    _, collector, league = runtime()
    plan, _ = league.build_generation_plan(1, RULE, 19)

    def decline(policy, pid, batch):
        n = len(batch["seats"])
        return torch.zeros(n, dtype=torch.int32), torch.zeros(n)

    monkeypatch.setattr(collector, "_infer_policy_batch_gpu", decline)
    with pytest.raises(LivenessFault) as err:
        collector.collect(plan, {0: None})
    saved = json.loads(err.value.save(tmp_path, generation=5).read_text())
    row, = saved["faults"]
    assert not saved["valid"] and row["episode_id"] == 19 and row["seed"] == plan[0].seed
    assert row["picks"] == [0] * 192 and row["redeals"] == 64
    with pytest.raises(LivenessFault) as err:
        _play_one_match(Env(), plan[0].seed, RULE, (NeverCall(),) * 3)
    assert err.value.rows[0]["picks"] == row["picks"]


def test_trainer_fault_quarantine_and_preflight(tmp_path, monkeypatch):
    import signal
    from ddz.cli.train import main
    from ddz.cli.trial_report import summarize, trial

    monkeypatch.setattr(signal, "signal", lambda *args: None)
    run = tmp_path / "run"
    argv = ["--device", "cpu", "--arch", "small_v1", "--run-dir", str(run),
            "--max-gens", "1", "--threads", "2", "--envs-per-thread", "2",
            "--episodes-per-gen", "4", "--eval-interval", "0"]
    main(argv)
    report = trial(run, 0.0)
    assert report["totals"]["episodes"] == 4
    assert report["totals"]["generations"] == 1
    assert report["rates"]["rows_per_s"] > 0
    raw = json.loads((run / "metrics.jsonl").read_text())
    # The last batch below incurred compute but stopped before AdamW.
    stopped = {**raw, "kl_early_stopped": True, "minibatch_sizes": [2, 3],
               "updated_rows": 2, "opt_steps": 1, "completed_epochs": 0}
    summary = summarize([stopped], epochs=2)
    assert summary["totals"]["updated_rows"] == 2
    assert summary["rates"]["full_epoch_rows_per_s"] is None
    with pytest.raises(ValueError, match="PPO accounting"):
        summarize([{**stopped, "updated_rows": 5}], epochs=2)
    with pytest.raises(ValueError, match="Nonfinite"):
        summarize([{**raw, "loss_v": float("nan")}], epochs=2)
    with pytest.raises(ValueError, match="Non-contiguous"):
        summarize([raw, raw], epochs=2)
    with pytest.raises(ValueError, match="warm-up"):
        trial(run, 3600.)
    path = run / "ckpt_latest.pt"
    before = {p: p.read_bytes() for p in [path, run / "manifest.json", run / "metrics.jsonl"]}
    with pytest.raises(ValueError, match="rule_id"):
        main(argv + ["--resume", str(path), "--rule", "dz_fixed_v1"])
    assert all(p.read_bytes() == data for p, data in before.items())

    def fail(*args, **kwargs):
        raise LivenessFault([dict(seed=99, episode_id=5, seat_policy=[0, 0, 0], picks=[0] * 192)])

    monkeypatch.setattr(Collector, "collect", fail)
    with pytest.raises(RuntimeError, match="Invalid collection"):
        main(argv + ["--resume", str(path), "--max-gens", "2"])
    fault, = (run / "faults").glob("fault_*.json")
    assert json.loads(fault.read_text())["generation"] == 2
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["resume_sha256"] == sha256(before[path]).hexdigest()
    assert len(manifest["engine_sha256"]) == 64
    assert path.read_bytes() == before[path]
    assert (run / "metrics.jsonl").read_bytes() == before[run / "metrics.jsonl"]
