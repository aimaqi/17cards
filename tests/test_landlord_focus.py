import pytest
import torch

from ddz.env.types import ActorBatch, CSR
from ddz.nn.joint import JointModel
from ddz.nn.landlord_focus import FocusedTeam, chains, tactics
from ddz.nn.model import load_arch_config
from ddz.obs.csr import segment_log_softmax, segment_owner
from ddz.train import champion as ch
from ddz.train.arena import load_policy
from ddz.train.checkpoint import load_checkpoint, save_checkpoint, save_policy_only
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan
from ddz.train.landlord_focus import anchor_penalty, focus_weights, select_landlord, situations
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner, LearnerConfig


def test_public_split_run_reserve_and_short_hand_risk():
    cards = torch.zeros(1, 7, 15, dtype=torch.uint8)
    cards[0, 0, :5] = torch.tensor([2, 1, 1, 1, 1])
    cards[0, 0, 13:] = 1
    cards[0, 6, 6] = 1
    pub = torch.zeros(1, 109, dtype=torch.uint8)
    pub[0, 23:26] = torch.tensor([8, 1, 2])
    rec = torch.zeros(4, 19, dtype=torch.uint8)
    rec[range(4), [0, 2, 13, 14]] = 1
    rec[:, 15] = rec[:, 18] = 1
    rec[:, 16] = torch.tensor([0, 2, 13, 14])
    features = tactics(cards, pub, rec, torch.zeros(4, dtype=torch.long))
    assert features.shape == (4, 35)
    assert features[:, 0].tolist() == [1, 0, 0, 0]
    assert features[:, 6].tolist() == [0, .25, 0, 0]
    assert features[:, 9].tolist() == [2, 2, 1, 1]
    assert features[:, 14].tolist() == [0, 0, 1, 1]
    assert features[:, 25:27].tolist() == [[1, 0], [1, 0], [0, 0], [0, 0]]
    # JQKA2 cannot be used as a straight.
    hand = torch.zeros(1, 15, dtype=torch.uint8)
    hand[:, 8:13] = 1
    assert chains(hand).sum() == 0


def test_landlord_focus_weights_depend_on_state_not_final_score():
    pub = torch.zeros(5, 109, dtype=torch.uint8)
    pub[:, 24:26] = 9
    pub[:2, 22] = 1
    pub[1, 26] = 1
    pub[3, 25] = 2
    pub[4, 35:37] = 1
    w = focus_weights(pub)
    assert w.mean().item() == pytest.approx(1.)
    assert w[0] > w[1] > w[2] and w[3] > w[2] and w[4] > w[2]
    assert situations(pub)['high'].tolist() == [False]*4 + [True]


def test_landlord_only_update_resume_and_deployment(tmp_path):
    torch.manual_seed(32)
    cfg = load_arch_config('small_v1')
    base = Learner(JointModel(cfg), LearnerConfig(), 'cpu')
    save_checkpoint(tmp_path/'base.pt', base, ch.RULE, 10, 11, 100, 10, 10)
    save_policy_only(tmp_path/'policy.pt', base.publish(), ch.RULE, 10, 100)
    team, ck = [torch.load(tmp_path/f, weights_only=True) for f in ('policy.pt', 'base.pt')]
    model = JointModel(cfg, landlord_only=True)
    with pytest.raises(ValueError, match='matching'):
        model.initialize_focus(dict(team, generation=11), ck)
    model.initialize_focus(team, ck)
    assert not any(p.requires_grad for p in model.actor.farmer_head.parameters())
    learner = Learner(model, LearnerConfig(ppo_epochs=1, weight_decay=0), 'cpu')
    learner.configure_plan(TrainingPlan(10, 2e-5, 5e-6, 100, .015, 10., True, 2.))
    league = LeaguePool('cpu', seed=ch.FOCUS_SEED, snapshot_interval=ch.JOINT_SNAPSHOT)
    collector = Collector(1, 4, False, 'cpu')
    league.add_anchor(learner.publish(), 10)
    learner.landlord_reference = league.initial_anchor.policy
    plan, end = league.build_generation_plan(24, ch.RULE, 11)
    batch, _ = collector.collect(plan, {0:learner.publish()}, full_history=False)
    obs = ActorBatch(batch.cards, batch.public, batch.hist, batch.mask)
    csr = CSR(batch.legal_rec, batch.offsets)
    original = base.publish().act_logits(obs, csr)
    assert torch.equal(learner.publish().act_logits(obs, csr), original)
    rows = select_landlord(batch)
    assert rows.num_rows < batch.num_rows and (rows.offsets.diff() > 1).all()
    assert (rows.public[:, 3] & rows.public[:, 15]).all()
    selected = ActorBatch(rows.cards, rows.public, rows.hist, rows.mask)
    scores = model.logits(model.encode(selected), selected, CSR(rows.legal_rec, rows.offsets))
    idx = rows.offsets[:-1].long() + rows.picks
    torch.testing.assert_close(segment_log_softmax(scores, rows.offsets)[idx], rows.old_logp)
    start, dest = tmp_path/'start', tmp_path/'trained'
    save_checkpoint(start/ch.CKPT, learner, ch.RULE, 10, 11, 100, 10, 24)
    stats = learner.update(rows, generation=11)
    assert stats.opt_steps > 0
    save_checkpoint(dest/ch.CKPT, learner, ch.RULE, 11, end, 100+rows.num_rows, end-1, 24,
                    collector=collector, league=league)
    assert len(ch.audit_joint_update(start, dest)) == 7
    with pytest.raises(ValueError, match='mode mismatch'):
        load_checkpoint(dest/ch.CKPT, base)
    other = Learner(JointModel(cfg, landlord_only=True), LearnerConfig(), 'cpu')
    load_checkpoint(dest/ch.CKPT, other, collector=collector, league=league)
    assert other.landlord_reference is league.initial_anchor.policy
    save_policy_only(dest/ch.POLICY, other.publish(), ch.RULE, 11, 100+rows.num_rows)
    owners = segment_owner(csr.offsets, total_actions=len(original))
    protected = ((obs.public[:,3] & obs.public[:,15]) == 0)[owners]
    for path in (dest/ch.CKPT, dest/ch.POLICY):
        policy, _ = load_policy(path, torch.device('cpu'))
        assert isinstance(policy, FocusedTeam)
        result = policy.act_logits(obs, csr)
        assert torch.equal(result[protected], original[protected])
        assert not torch.equal(result[~protected], original[~protected])
        assert torch.equal(result, learner.publish().act_logits(obs, csr))
    damaged = torch.load(dest/ch.CKPT, weights_only=True)
    damaged['model']['actor.farmer_head.score.6.weight'][0, 0] += .1
    torch.save(damaged, dest/ch.CKPT)
    with pytest.raises(ValueError, match='Frozen parameter'):
        ch.audit_joint_update(start, dest)


def test_focus_interventions_are_landlord_only():
    from ddz.cli.bench_landlord import intervention_bits
    pub = torch.zeros(6, 109, dtype=torch.uint8)
    pub[:5, 3] = 1
    pub[:4, 15] = 1
    pub[:2, 22] = 1
    pub[1, 26] = 1
    pub[:2, 24:26] = 17
    pub[1, 35] = 2
    pub[3:, 35:37] = 1
    assert intervention_bits(pub.numpy()).tolist() == [1, 2 | 16, 4 | 8, 4 | 8 | 16, 0, 0]


def test_high_stakes_anchor_uses_only_pre_action_multiplier():
    pub = torch.zeros(2, 109, dtype=torch.uint8)
    pub[1, 35:37] = 1
    owner = torch.tensor([0, 0, 1, 1])
    ref = torch.tensor([.75, .25, .75, .25]).log().requires_grad_()
    current = torch.full((4,), .5).log().requires_grad_()
    assert anchor_penalty(pub, owner, ref, ref).item() == 0
    loss = anchor_penalty(pub, owner, ref, current)
    assert loss.item() > 0
    loss.backward()
    assert ref.grad is None
    torch.testing.assert_close(current.grad[2:], 3 * current.grad[:2])



def test_high_stakes_regression_blocks_promotion():
    scores = {mode: dict(mean_diff=.1, ci95=[.02, .2], high=dict(count=0)) for mode in ch.MODES}
    assert ch.passes(scores)
    scores['free']['high'] = dict(count=300, mean_diff=-1, ci95=[-1.9, -.1])
    assert not ch.passes(scores)
    scores['free']['high']['ci95'][1] = .2
    assert ch.passes(scores)
