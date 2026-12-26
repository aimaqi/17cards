from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ddz.cli.bench_latency import public_positions
from ddz.cli.train_unified import MixedCollector, ROTATION, collect_stats, initialize, schedule
from ddz.eval import assets
from ddz.eval.douzero import DouZero
from ddz.env.env import Env
from ddz.env.types import NUM_RANKS, Phase
from ddz.nn.export import PolicyOnly
from ddz.nn.model import Model, load_arch_config
from ddz.nn.policy import PlayHead, StateTrunk
from ddz.obs.encoder import Encoder, expand_hist
from ddz.train.arena import load_policy
from ddz.train.checkpoint import save_policy_only
from ddz.train.learner import Learner, LearnerConfig


def mixed_batch():
    env = Env()
    env.reset(2026, 'classic_rob_v1')
    views, labels, actions = [], [], []
    turns = 0
    while turns < 3:
        choices = {}
        turns += env.phase == Phase.PLAY
        for seat in env.pending():
            views.append(env.observe(seat))
            labels.append(env.training_state(seat))
            legal = env.legal(seat)
            actions.append(legal)
            choices[seat] = legal[-1] if env.phase == Phase.CALL else legal[0]
        env.step(choices)
    enc = Encoder()
    return enc.actor(views), enc.actions(actions), enc.critic(labels)


@pytest.mark.parametrize('arch', ['unified_v1_small', 'unified_v1'])
def test_unified_shared_actor_and_export(arch, tmp_path):
    torch.manual_seed(2026)
    model = Model(load_arch_config(arch))
    obs, legal, private = mixed_batch()
    assert obs.public[:, :4].sum(0).min() > 0
    assert obs.public[-3:, 15:18].sum(0).tolist() == [1, 1, 1]
    assert obs.public[0, 15:18].sum() == 0
    assert all(p.requires_grad for p in model.parameters())
    h = model.encode(obs)
    logits = model.logits(h, obs, legal)
    belief = model.belief(h)
    log_probs, _ = model.value(h, private)
    assert logits.shape == (len(legal.rec),) and logits.dtype == torch.float32
    assert belief.shape == (len(obs.cards), 15, 3)
    (-log_probs[:, 0].mean()).backward()
    assert all(p.grad is None for p in model.trunk.parameters())
    (logits.square().mean() + belief.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert (model.trunk.role_affine.weight.grad.abs().sum(0) > 0).all()
    assert model.play_head.candidate[0].weight.grad[:, -NUM_RANKS:].abs().sum() > 0

    path = tmp_path / 'policy.pt'
    save_policy_only(path, model.export_policy(), 'classic_rob_v1', 0, 0)
    actor, _ = load_policy(path, torch.device('cpu'))
    assert type(actor) is PolicyOnly and not hasattr(actor, 'critic_head')
    assert model.count_parameters()['deploy'] == sum(p.numel() for p in actor.parameters())
    with torch.inference_mode():
        actual, beta = actor(obs, legal)
        torch.testing.assert_close(actual, logits)
        torch.testing.assert_close(beta, belief)
        # The search worker advances each observer from a cached prefix.
        history = actor.history
        state = history.init_state(len(obs.cards), obs.cards.device, torch.float32)
        features = expand_hist(obs.hist, obs.mask)
        for part in (slice(0, 2), slice(2, None)):
            state = history.advance(state, features[:, part], obs.mask[:, part])
        cached = actor.act_logits(obs, legal, hist_vec=history.summarize(state))
        torch.testing.assert_close(cached, actual)


def test_unified_is_opt_in():
    legacy = Model(load_arch_config('large_v1'))
    assert type(legacy.trunk) is StateTrunk and type(legacy.play_head) is PlayHead
    assert legacy.count_parameters()['total'] == 3_011_081
    with pytest.raises(ValueError, match='Unified'):
        Model(replace(legacy.cfg, arch_profile='unified_v1_small'))


def test_latency_positions_replay():
    cases = list(public_positions(Path(__file__).parent / 'fixtures/latency_classic_rob_v1.jsonl'))
    assert len(cases) == 144
    assert sum(len(legal) for _, legal in cases) == 1827
    assert {v.public[15:18].argmax() for v, _ in cases} == {0, 1, 2}


def test_ppo_start_requires_paired_critic(tmp_path):
    model = Model(load_arch_config('unified_v1'))
    path = tmp_path / 'policy.pt'
    save_policy_only(path, model.export_policy(), 'classic_rob_v1', 256, 100)
    data = dict(policy='wrong', critic=model.critic_head.state_dict())
    torch.save(data, tmp_path / 'critic.pt')
    with pytest.raises(ValueError, match='matching'):
        initialize(tmp_path)
    data['policy'] = assets.digest(path)
    torch.save(data, tmp_path / 'critic.pt')
    restored, origin, _ = initialize(tmp_path)
    assert all(p.requires_grad for p in restored.parameters())
    assert all(torch.equal(p, restored.state_dict()[k]) for k, p in model.state_dict().items())
    assert restored.history.event_proj.weight.data_ptr() != origin.history.event_proj.weight.data_ptr()


def test_ppo_rotation_and_seed_partition():
    seen = set()
    for generation, expected in enumerate(ROTATION, start=1):
        name, plan = schedule(generation, 24)
        assert name == expected
        assert [r.episode_id for r in plan] == list(range(24*(generation-1)+1, 24*generation+1))
        assert all(2**62 <= r.seed < 2**63 and r.seed not in seen for r in plan)
        seen.update(r.seed for r in plan)
        opponent_seats = torch.tensor([r.seat_policy for r in plan])
        assert opponent_seats.sum(0).tolist() == ([0]*3 if name == 'self' else [6]*3)
    assert len(seen) == len(ROTATION)*24


@pytest.mark.skipif(not (assets.ROOT / 'DouZero').is_dir(), reason='optional pinned DouZero')
def test_ppo_external_seats_are_not_learner_rows():
    dev = torch.device('cpu')
    teacher = DouZero('douzero-adp', dev)
    learner = Learner(Model(load_arch_config('unified_v1_small')),
                      LearnerConfig(ppo_epochs=1, minibatch_states=256, microbatch_max_states=256), dev)
    sampler = MixedCollector(2, 6, False, device=dev)
    name, plan = schedule(4, 12)
    assert name == 'douzero-adp'
    b, stats = sampler.games(learner.publish(), teacher, plan)
    assert 0 < b.num_rows < stats.total_decisions_all_seats
    by_id = {r.episode_id: r.seat_policy for r in plan}
    assert all(by_id[i][s] == 0 for i, s in zip(b.episode_ids.tolist(), b.seats.tolist()))
    audit = collect_stats(sampler.pool.episode_results(include_actions=False), True)
    assert audit['frozen_seats'] == 9
    assert learner.update(b).opt_steps > 0
    assert all(p.grad is not None for p in learner.model.parameters())
