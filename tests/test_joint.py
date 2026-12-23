from dataclasses import asdict

import pytest
import torch

from ddz.cli import champion as cli
from ddz.env.rules import load_rule_spec
from ddz.env.types import ActorBatch, CSR
from ddz.nn.farmers import TeamPolicy
from ddz.nn.joint import DECISIONS, JointModel, decision_counts
from ddz.nn.model import Model, load_arch_config
from ddz.obs.csr import segment_log_softmax
from ddz.obs.schema import encoder_hash
from ddz.train import champion as ch
from ddz.train.arena import load_policy
from ddz.train.checkpoint import save_checkpoint, save_policy_only, load_checkpoint
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan
from ddz.train.learner import Learner, LearnerConfig
from ddz.train.league import LeaguePool


def sources():
    torch.manual_seed(42)
    cfg = load_arch_config('small_v1')
    base = Model(cfg)
    team = TeamPolicy(base.export_policy())
    meta = dict(rule_id=ch.RULE, rule_spec=asdict(load_rule_spec(ch.RULE)),
                encoder_hash=encoder_hash(), arch_cfg=asdict(cfg), generation=10, total_rows=400)
    return (dict(meta, schema=TeamPolicy.schema, model=team.state_dict()),
            dict(meta, schema='ddz_ckpt_v1.5', model=base.state_dict(), total_episodes=10, next_episode_id=11))


def test_joint_requires_matching_base_and_active_specialists():
    team, source = sources()
    model = JointModel(load_arch_config('small_v1'))
    model.initialize(team, source)
    for k, t in team['model'].items():
        assert torch.equal(t, model.actor.state_dict()[k])
    with pytest.raises(ValueError, match='Incompatible'):
        model.initialize(dict(team, generation=11), source)
    with pytest.raises(ValueError, match='Incompatible'):
        model.initialize(dict(team, farmer_cover='plain'), source)
    key = 'bid_head.fc2.weight'
    with pytest.raises(ValueError, match='base weights'):
        model.initialize(dict(team, model={**team['model'], key: team['model'][key]+1}), source)
    team['model']['farmer_mix'][1] = 0
    with pytest.raises(ValueError, match='active specialists'):
        model.initialize(team, source)


def runtime():
    model = JointModel(load_arch_config('small_v1'))
    learner = Learner(model, LearnerConfig(ppo_epochs=1, minibatch_states=256, weight_decay=0), 'cpu')
    return learner, Collector(1, 4, False, 'cpu'), LeaguePool('cpu', snapshot_interval=1)


def test_joint_ppo_export_and_exact_resume(tmp_path):
    team, source = sources()
    learner, collector, league = runtime()
    learner.model.initialize(team, source)
    learner.configure_plan(TrainingPlan(10, 2e-5, 5e-6, 100, .015, 6., True, 1.5))
    league.enable_long(4, 2)
    league.add_anchor(learner.publish(), 10)

    def save(name, g, end, rows):
        path = tmp_path / name
        save_checkpoint(path / ch.CKPT, learner, ch.RULE, g, end, rows, end-1, 16,
                        collector=collector, league=league)
        save_policy_only(path / ch.POLICY, learner.publish(), ch.RULE, g, rows)
        return path

    def step(g, start):
        plan, end = league.build_generation_plan(16, ch.RULE, start)
        batch, _ = collector.collect(plan, league.build_policy_map(learner.publish()), full_history=False)
        assert min(decision_counts(batch).values()) > 0
        obs = ActorBatch(batch.cards, batch.public, batch.hist, batch.mask)
        csr = CSR(batch.legal_rec, batch.offsets)
        with torch.no_grad():
            logits = learner.model.logits(learner.model.encode(obs), obs, csr)
            assert torch.equal(logits, learner.publish().act_logits(obs, csr))
            picked = segment_log_softmax(logits, batch.offsets)[batch.offsets[:-1].long() + batch.picks]
            torch.testing.assert_close(picked, batch.old_logp, atol=1e-5, rtol=1e-5)
        stats = learner.update(batch, generation=g)
        assert stats.opt_steps > 0 and not stats.kl_early_stopped
        league.add_anchor(learner.publish(), g)
        return end, batch.num_rows, batch.picks.tolist(), stats.minibatch_kl

    initial = save('initial', 10, 11, 400)
    end, rows, *_ = step(11, 11)
    branch = save('branch', 11, end, 400+rows)
    assert set(ch.audit_joint_update(initial, branch)) == {*DECISIONS, 'critic'}
    exported, _ = load_policy(branch / ch.POLICY, torch.device('cpu'))
    raw, _ = load_policy(branch / ch.CKPT, torch.device('cpu'))
    assert isinstance(exported, TeamPolicy) and not hasattr(exported, 'critic_head')
    for k, t in learner.model.actor.state_dict().items():
        assert torch.equal(t, exported.state_dict()[k]) and torch.equal(t, raw.state_dict()[k])
    expected = step(12, end)
    weights = learner.model.state_dict()
    learner, collector, league = runtime()
    load_checkpoint(branch / ch.CKPT, learner, rule_id=ch.RULE, collector=collector, league=league)
    assert step(12, end) == expected
    for key, t in learner.model.state_dict().items():
        assert torch.equal(t, weights[key])
    old = Learner(Model(learner.model.cfg), LearnerConfig(), 'cpu')
    with pytest.raises(ValueError, match='Joint model mismatch'):
        load_checkpoint(branch / ch.CKPT, old)


def test_joint_role_regression_veto_and_extension(tmp_path, monkeypatch):
    scores = {mode: dict(mean_diff=.2, ci95=[.1, .3]) for mode in ch.MODES}
    roles = {role: dict(mean_diff=0., ci95=[-.2, .1]) for role in ('landlord','farmer_up','farmer_down')}
    scores['shared']['seat_changes'] = roles
    assert ch.passes(scores)
    roles['farmer_down'] = dict(mean_diff=-.2, ci95=[-.4, -.01])
    assert not ch.passes(scores)
    del roles['landlord']
    with pytest.raises(ValueError, match='Incomplete'):
        ch.passes(scores)
    monkeypatch.setattr(ch, 'publish', lambda *args: None)
    state = dict(pending=None, latest=dict(joint=True), completed=1, stages=[dict(gens=4)],
                 offset=0, seeds=128)
    extended = cli.extend(tmp_path, state, 2, None)
    assert len(extended['stages']) == 9 and extended['stages'][-1] == dict(seconds=900)
    with pytest.raises(ValueError, match='resume'):
        cli.extend(tmp_path, extended, None, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA graphs')
@pytest.mark.parametrize('landlord_only', [False, True])
def test_joint_incremental_graph_matches_full_history_log_probs(landlord_only):
    """The farmer scorer consumes the two latest public plays as well as the GRU."""
    torch.manual_seed(107)
    policy = JointModel(load_arch_config('large_v1'), landlord_only=landlord_only).export_policy().cuda()
    if landlord_only:
        policy.landlord_head.tactics.net[-1].weight.normal_(0., .01)
    old = torch.get_float32_matmul_precision()
    try:
        collector = Collector(1, 8, False, 'cuda', use_bf16=False, incremental_gru=True, cuda_graphs=True)
        torch.set_float32_matmul_precision('highest')
        plan, _ = LeaguePool('cuda').build_generation_plan(16, ch.RULE, 1)
        batch, stats = collector.collect(plan, {0: policy}, full_history=True)
        assert stats.graph_batches and min(decision_counts(batch).values()) > 0
        obs = ActorBatch(batch.cards.cuda(), batch.public.cuda(), batch.hist.cuda(), batch.mask.cuda())
        csr = CSR(batch.legal_rec.cuda(), batch.offsets.cuda())
        lp = segment_log_softmax(policy.act_logits(obs, csr), csr.offsets)
        picked = lp[csr.offsets[:-1].long() + batch.picks.cuda()]
        torch.testing.assert_close(picked.cpu(), batch.old_logp, atol=1e-5, rtol=1e-5)
    finally:
        torch.set_float32_matmul_precision(old)
