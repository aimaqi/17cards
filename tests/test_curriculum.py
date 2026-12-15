from argparse import Namespace
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch

from ddz.cli.check_curriculum import evaluate
from ddz.cli.train import configure_training
from ddz.env.rules import value_support
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import load_policy
from ddz.train.checkpoint import load_checkpoint, save_checkpoint
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan, allowed_scores, play_groups, teacher_targets
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner, LearnerConfig


RULE = 'classic_rob_v1'
PLAN = TrainingPlan(0, 1.e-4, 4.e-5, 10, .015, 6., mask_value=True, high_value_weight=1.75)
FOCUS = replace(PLAN, teacher_coef=.003, teacher_rows=50, opening_weight=4., partner_weight=2.)


class PublicTeacher:
    meta = {'name': 'last legal'}

    def choose(self, b):
        assert set(b) == {'cards','public','hist','mask','legal_rec','offsets'}
        assert b['public'][:, 3].all()
        assert b['offsets'][0] == 0 and b['offsets'][-1] == len(b['legal_rec'])
        counts = np.diff(b['offsets'])
        assert (counts > 1).all()
        return counts - 1


def make_learner():
    return Learner(Model(load_arch_config("small_v1")), LearnerConfig(
        minibatch_states=160, microbatch_max_states=53, microbatch_max_actions=320), 'cpu')


def collect(learner, rule=RULE, count=24):
    collector = Collector(2, 3, False, 'cpu', seed=42)
    league = LeaguePool('cpu', seed=5000)
    specs, _ = league.build_generation_plan(count, rule, 200)
    return collector.collect(specs, {0:learner.publish()}, full_history=False)[0]


def test_cosine_and_validation():
    start = replace(PLAN, start=45724)
    rates = [start.rate(i) for i in range(45725, 45736)]
    assert rates[0] == pytest.approx(PLAN.lr)
    assert rates[-2:] == [PLAN.lr_final]*2
    assert rates == sorted(rates, reverse=True)
    assert rates[4]+rates[5] == pytest.approx(PLAN.lr+PLAN.lr_final)
    with pytest.raises(ValueError):
        start.rate(45724)
    for bad in (dict(decay_gens=1), dict(lr_final=0.), dict(lr_final=.1),
                dict(high_value_weight=float('nan')), dict(teacher_coef=-1.),
                dict(kl_stop=0.), dict(opening_weight=2.), dict(teacher_rows=0)):
        with pytest.raises(ValueError):
            replace(PLAN, **bad)


def test_payout_mask_for_all_double_choices_and_seats():
    z = torch.from_numpy(value_support())
    for phase in range(3):
        pub = torch.zeros((1,109),dtype=torch.uint8)
        pub[0,phase]=1
        assert allowed_scores(pub,z).all()
    for landlord, p, ds in product(range(3), (0,1,2,6,15,18), product((1,2), repeat=3)):
        pub = torch.zeros((1,109),dtype=torch.uint8)
        pub[0,3] = pub[0,15+landlord] = 1
        pub[0,35:38] = torch.tensor([min(p,3),min(max(p-3,0),13),int(p>16)])
        for i, d in enumerate(ds):
            pub[0,39+i*3+d] = 1
        scale = 1 << int(pub[0,35:38].sum())
        unit = ds[0]*(ds[1]+ds[2] if not landlord else ds[landlord])*scale
        expected = {sign*unit*(1<<k) for sign in (-1,1) for k in range(22)}
        actual = set(z[allowed_scores(pub,z)[0]].tolist())
        assert actual == expected.intersection(z.tolist())
        assert unit in actual and 0 not in actual


@pytest.mark.parametrize('rule', [RULE, 'dz_fixed_v1'])
def test_mask_retains_real_returns_and_stops_value_gradient(rule):
    learner = make_learner()
    learner.configure_plan(PLAN)
    batch = collect(learner, rule)
    z = torch.from_numpy(value_support())
    bins = torch.searchsorted(z, batch.targets)
    assert allowed_scores(batch.public,z).gather(1,bins[:,None]).all()
    h = torch.randn(batch.num_rows,learner.model.cfg.trunk_dim,requires_grad=True)
    lp, v = learner.value(h, batch.private,batch.public)
    assert torch.isfinite(v).all()
    torch.testing.assert_close(lp.exp().sum(1),torch.ones_like(v))
    loss = -lp.gather(1,bins[:,None]).mean()
    loss.backward()
    assert h.grad is None
    assert all(torch.isfinite(p.grad).all() for p in learner.model.critic_head.parameters())
    batch.targets[torch.nonzero(batch.public[:,3])[0]] = 0
    with pytest.raises(ValueError,match="support"):
        learner.update(batch,generation=1)


def test_opening_and_partner_are_relative_to_actor():
    p = np.zeros((9,109),np.uint8)
    p[:,3]=1
    p[[0,1,2],15]=1
    p[1,26]=1
    p[[3,4,5],16]=1
    p[[6,7,8],17]=1
    p[[3,7],21]=1
    p[[4,6],20]=1
    p[[5,8],22]=1
    p[8,3]=0
    playable, opening, partner = play_groups(p,np.array([2,2,1,2,2,2,2,2,2]))
    assert np.flatnonzero(playable).tolist()==[0,1,3,4,5,6,7]
    assert np.flatnonzero(opening).tolist()==[0]
    assert np.flatnonzero(partner).tolist()==[3,6]


def test_teacher_budget_privacy_normalization_and_rng():
    learner = make_learner()
    batch = collect(learner)
    snapshot = [x.clone() for x in (batch.picks,batch.old_logp,batch.targets)]
    teacher = PublicTeacher()
    a = teacher_targets(batch,teacher,FOCUS,7)
    different_hidden = replace(batch,private=torch.zeros_like(batch.private),
                               targets=-batch.targets,belief_targets=torch.zeros_like(batch.belief_targets))
    b = teacher_targets(different_hidden,teacher,FOCUS,7)
    assert torch.equal(a.weights,b.weights) and torch.equal(a.picks,b.picks)
    assert a.counts['labeled']==50 and (a.weights>0).sum()==50
    assert a.weights.mean().item()==pytest.approx(1)
    assert not torch.equal(a.weights,teacher_targets(batch,teacher,FOCUS,8).weights)
    rows = a.weights.nonzero().flatten()
    assert torch.equal(a.picks[rows],torch.diff(batch.offsets)[rows]-1)
    all_rows = teacher_targets(batch,teacher,replace(FOCUS,teacher_rows=batch.num_rows),7)
    eligible, opening, partner = play_groups(batch.public.numpy(),np.diff(batch.offsets.numpy()))
    assert opening.sum()==24 and partner.sum()>0
    expected = eligible*np.where(opening,4.,np.where(partner,2.,1.))
    np.testing.assert_allclose(all_rows.weights.numpy(),expected/expected.mean(),rtol=1e-6)
    for x, y in zip(snapshot, (batch.picks,batch.old_logp,batch.targets)):
        assert torch.equal(x,y)
    teacher.choose = lambda b: np.diff(b['offsets'])
    with pytest.raises(ValueError,match='teacher action'):
        teacher_targets(batch,teacher,FOCUS,7)


def test_kl_guard_rejects_auxiliary_gradients_and_malformed_targets():
    learner=make_learner()
    learner.configure_plan(FOCUS)
    batch=collect(learner)
    before={k:x.clone() for k,x in learner.model.state_dict().items()}
    with pytest.raises(ValueError,match='teacher'):
        learner.update(batch,generation=1)
    with pytest.raises(ValueError,match='support'):
        learner.update(replace(batch,targets=torch.full_like(batch.targets,5)),generation=1,teacher=PublicTeacher())
    stats=learner.update(replace(batch,old_logp=batch.old_logp+2.),generation=1,teacher=PublicTeacher())
    assert stats.kl_early_stopped and stats.opt_steps==stats.updated_rows==0
    assert stats.loss_teacher==0 and not learner.optimizer.state
    assert all(torch.equal(v,before[k]) for k,v in learner.model.state_dict().items())


def test_teacher_has_an_effect_and_checkpoint_restores_plan(tmp_path):
    torch.manual_seed(702)
    learner = make_learner()
    other = make_learner()
    other.model.load_state_dict(learner.model.state_dict())
    batch = collect(learner)
    learner.configure_plan(FOCUS)
    other.configure_plan(PLAN)
    stats = learner.update(batch,generation=1,teacher=PublicTeacher())
    other.update(batch,generation=1)
    assert stats.teacher_counts['labeled']==50 and stats.loss_teacher>0
    assert not all(torch.equal(x,y) for x,y in zip(learner.model.play_head.parameters(),
                                                    other.model.play_head.parameters()))
    saved=tmp_path/'ckpt.pt'
    save_checkpoint(saved,learner,RULE,1,25,batch.num_rows,24,24)
    loaded = make_learner()
    ckpt=load_checkpoint(saved,loaded,rule_id=RULE)
    assert ckpt['schema']=='ddz_ckpt_v1.5' and loaded.plan==FOCUS
    policy,meta=load_policy(saved,torch.device('cpu'))
    assert meta['generation']==1
    assert all('critic' not in k for k in policy.state_dict())
    for item in (loaded,learner):
        item.update(batch,generation=2,teacher=PublicTeacher())
        assert item.optimizer.param_groups[0]['lr']==FOCUS.rate(2)
    assert all(torch.equal(x,y) for x,y in zip(loaded.model.parameters(),learner.model.parameters()))


def test_training_options_inherit_and_restart_when_requested():
    learner=make_learner()
    learner.configure_plan(PLAN)
    opts=Namespace(lr=None,lr_final=None,lr_decay_gens=None,kl_stop=None,adv_clip=None,
                   mask_value=None,high_value_weight=None,teacher_coef=None,teacher_rows=None,
                   opening_weight=None,partner_weight=None,seed=222)
    assert configure_training(opts,learner,6) is None
    assert learner.plan==PLAN
    opts.kl_stop=.01
    configure_training(opts,learner,6)
    assert learner.plan.start==0 and learner.plan.kl_stop==.01
    opts.lr_decay_gens=0
    configure_training(opts,learner,6)
    assert learner.plan.start==6 and learner.plan.lr_final==PLAN.lr


def test_fixed_development_diagnostics(tmp_path):
    learner=make_learner()
    learner.configure_plan(PLAN)
    path=tmp_path/'ckpt.pt'
    save_checkpoint(path,learner,RULE,5,5,200,4,4)
    args=Namespace(rule=RULE,arch='small_v1',device='cpu',batch=4,episodes=7,threads=1,
                   offset=300,seed=20,reference=path,candidate=[path])
    results=evaluate(args,PublicTeacher())
    a,b=results['checkpoints']
    assert a==b and a['behavior']['opening']['rows']==7
    assert a['value']['all']['rows']>a['behavior']['play']['rows']
    args.offset=2**62
    with pytest.raises(ValueError,match='range'):
        evaluate(args,PublicTeacher())


def test_disable_distillation_without_changing_schedule():
    learner = make_learner()
    learner.configure_plan(FOCUS)
    opts = Namespace(lr=None, lr_final=None, lr_decay_gens=None, kl_stop=None, adv_clip=None,
                     mask_value=None, high_value_weight=None, teacher_coef=0., teacher_rows=None,
                     opening_weight=None, partner_weight=None, seed=222)
    assert configure_training(opts, learner, 6) is None
    assert learner.plan == replace(FOCUS, teacher_coef=0., opening_weight=1., partner_weight=1.)


def test_pooled_high_multiplier_metrics_and_warmup():
    from ddz.cli.trial_report import summarize

    def record(gen, high, rmse):
        data = dict.fromkeys(("decisions","updated_rows","opt_steps","kl_early_stopped",
                              "redeals","forced_decisions","forced_train_rows","network_decisions",
                              "infer_batches","graph_batches","history_positions","collect_s","gather_s",
                              "infer_s","step_s","replay_s","old_v_s","update_s","peak_allocated_gib",
                              "peak_reserved_gib","rss_gib","liveness_faults"),0)
        data.update(gen=gen, first_episode_id=gen, next_episode_id=gen+1, episodes=1,
                    wall_total_s=gen, rows=10, total_rows=10*gen, updated_rows=10, opt_steps=1,
                    completed_epochs=1, minibatch_sizes=[10], minibatch_kl=[.001],
                    minibatch_grad_norm=[.2], lr=.001/gen, high_rows=high, high_value_rmse=rmse,
                    high_adv_clip_frac=0., teacher_counts=dict(eligible=9, labeled=5, opening=1, partner=1),
                    teacher_s=.1, loss_teacher=.5, league=dict(frozen_seat_counts=[1,0,0],
                    mixed_farmers=0, lineups=[dict(games=1,pids=[0,0,0])],current_vs_frozen={}))
        return data

    rows = [record(1,9,12.),record(2,1,3.),record(3,3,5.)]
    diag = summarize(rows,1,warmup=1)["diagnostics"]
    assert diag["first_lr"]==.0005 and diag["last_lr"]==.001/3
    assert diag["high_value_rmse"]==pytest.approx(np.sqrt((9+3*25)/4))
    assert diag["teacher_counts"]["labeled"]==10 and diag["loss_teacher"]==.5
    rows[1]["teacher_counts"]["labeled"]=10
    with pytest.raises(ValueError,match="teacher counts"):
        summarize(rows,1)
