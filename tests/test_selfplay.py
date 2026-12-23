from types import SimpleNamespace

import pytest
import torch

from ddz.cli.champion import stage_pool
from ddz.eval.assets import digest
from ddz.nn.joint import JointModel
from ddz.nn.model import load_arch_config
from ddz.train import selfplay
from ddz.train.checkpoint import save_policy_only
from ddz.train.collector import Collector
from ddz.train.league import LeaguePool, P5_OFFSET, deal_seed
from ddz.train.learner import Learner, LearnerConfig


RULE = 'classic_rob_v1'


def runtime():
    model = JointModel(load_arch_config('small_v1'))
    learner = Learner(model, LearnerConfig(weight_decay=0), 'cpu')
    league = LeaguePool('cpu', snapshot_interval=1)
    league.enable_long(2, 2)
    league.add_anchor(learner.publish(), 8)
    return learner, league


def test_rotation_mixed_seats_and_resume(tmp_path):
    learner, pool = runtime()
    actor = learner.publish()
    files = []
    for g in (8, 5):
        name = tmp_path / f'{g}.pt'
        save_policy_only(name, actor, RULE, g, 50)
        files.append((name, digest(name)))
    with pytest.raises(ValueError, match='identity'):
        pool.set_champions(files, actor, RULE, 7)
    with pytest.raises(ValueError, match='identity'):
        pool.set_champions([(name, 'bad')], actor, RULE, 8)
    pool.set_champions(files, actor, RULE, 8)
    assert all(not p.requires_grad for a in pool.champions for p in a.policy.parameters())
    pool.add_anchor(learner.publish(), 9)
    plans, end = pool.build_generation_plan(128, RULE, 1)
    assert plans[0].seed == deal_seed(pool.seed, P5_OFFSET + 1)
    assert any(pool.champions[0].policy_id in e.seat_policy for e in plans)
    assert not any(pool.champions[1].policy_id in e.seat_policy for e in plans)
    assert any(len(set(e.seat_policy)) == 3 for e in plans)
    _, restored = runtime()
    state = pool.state_dict()
    restored.load_state_dict(state, actor)
    restored.set_champions(files, actor, RULE, 9)
    a, _ = pool.build_generation_plan(128, RULE, end)
    b, _ = restored.build_generation_plan(128, RULE, end)
    assert [(e.seed, e.seat_policy) for e in a] == [(e.seed, e.seat_policy) for e in b]
    assert any(pool.champions[1].policy_id in e.seat_policy for e in b)
    with pytest.raises(ValueError, match='champion pool'):
        restored.load_state_dict(dict(state, deal_offset=0), actor)


def test_archive_retains_baseline_and_drops_rolled_back_opponent(tmp_path):
    p5 = dict(archive=[dict(file='old.pt', policy='old')], interval=1, per_role=1, teacher={})
    champions = [dict(folder=str(i), policy=str(i)) for i in range(6)]
    def hashes(records):
        files = stage_pool(tmp_path, dict(p5=p5, champions=records))['files']
        return [key for _, key in files]
    assert hashes(champions[:1]) == ['0', 'old']
    assert hashes(champions) == ['0', '3', '4', '5']
    assert hashes(champions[:-1]) == ['0', '2', '3', '4']


@pytest.mark.parametrize('score,expected', [(-4, None), (2, .15), (4, .5)])
def test_search_switch_settlement_filter(monkeypatch, score, expected):
    root = ('landlord', 7, [2], object(), ['prior', 'teacher'])
    decision = SimpleNamespace(action='teacher', candidates=[SimpleNamespace(action='prior')],
                               mode='landlord_paths', worlds_completed=240, discarded_batches=0)
    teacher = SimpleNamespace(analyze=lambda *a, **k: decision)
    monkeypatch.setattr(selfplay, 'finish', lambda s, p, a, pure: 2 if a == 'prior' else score)
    r = selfplay.label(root, teacher, None)
    assert r['accepted'] == (expected is not None)
    assert r.get('mix') == expected
    decision.discarded_batches = 1
    assert not selfplay.label(root, teacher, None)['accepted']


def test_search_replay_updates_only_three_role_heads():
    learner, pool = runtime()
    policy = learner.publish()
    collector = Collector(2, 4, False, 'cpu')
    plan, _ = pool.build_generation_plan(48, RULE, 1)
    collector.collect(plan, pool.build_policy_map(policy), full_history=False)
    rows = collector.pool.episode_results()
    examples = []
    seats = set()
    for role, seed, prefix, v, legal in selfplay.roots(rows, 2, 4):
        row = next(r for r in rows if r['seed'] == seed)
        assert row['seat_policy'][v.seat] == 0
        assert selfplay.ROLES[(v.seat - row['landlord']) % 3] == role
        seats.add(role)
        examples.append((v, legal, dict(accepted=True, choice=0, mix=.5)))
    assert seats == set(selfplay.ROLES)
    old = {k: t.clone() for k, t in learner.model.state_dict().items()}
    assert selfplay.update_policy(learner, policy, examples)['grad_norm'] > 0
    new = learner.model.state_dict()
    changed = [k for k, t in old.items() if not torch.equal(t, new[k])]
    assert all(k.startswith(('actor.landlord_head.', 'actor.farmer_head.')) for k in changed)
    for key, groups in [('actor.landlord_head.out.weight', 1), ('actor.farmer_head.score.6.weight', 2)]:
        assert (old[key] != new[key]).reshape(groups, -1).any(1).all()


def test_p5_promote_retain_and_rollback_keep_source_untouched(tmp_path, monkeypatch):
    from ddz.cli import champion as cli
    from ddz.train import champion as ch

    def pair(generation):
        folder = tmp_path / f'g{generation}'
        folder.mkdir()
        for name in (ch.CKPT, ch.POLICY):
            (folder / name).write_bytes(f'{generation}-{name}'.encode())
        return dict(generation=generation, folder=folder.name, joint=True,
                    policy=digest(folder / ch.POLICY), checkpoint=digest(folder / ch.CKPT))

    initial, stronger, weaker = map(pair, (10, 20, 30))
    p5 = dict(archive=[], interval=1, per_role=1, teacher={})
    state = dict(p5=p5, start=initial, latest=initial, champions=[initial],
                 pending=dict(candidate=stronger), seeds=100, offset=1000, completed=0, history=[])
    calls = []

    def match(root, a, b, offset, seeds, label):
        calls.append((b['generation'], offset, seeds))
        delta = .2 if a == stronger else -.2
        result = {k: dict(mean_diff=delta, ci95=[delta-.01, delta+.01]) for k in ch.MODES}
        result['shared']['seat_changes'] = {k: dict(mean_diff=0, ci95=[-.2, .2]) for k in selfplay.ROLES}
        return result

    monkeypatch.setattr(cli, 'match', match)
    state = cli.evaluate(tmp_path, state)
    assert digest(tmp_path / 'champion.pt') == stronger['policy']
    assert stage_pool(tmp_path, state)['files'][-1][1] == stronger['policy']
    state = cli.evaluate(tmp_path, dict(state, pending=dict(candidate=weaker)))
    assert calls == [(10, 1000, 100), (10, 1100, 200), (20, 1300, 100)]
    assert state['latest'] == weaker and state['champions'][-1] == stronger
    state = ch.rollback(tmp_path, state)
    assert state['latest'] == weaker and state['champions'] == [initial]
    assert digest(tmp_path / 'champion.pt') == initial['policy']
    ch.checked(tmp_path, initial)


def test_audit_excludes_foreign_deals(tmp_path):
    import json

    summary = dict(league=dict(versions={'1': dict(file_sha256='abc')}, champion_ids=[1],
                               deal_offset=P5_OFFSET), first_generation=12, last_generation=12,
                   frozen_seats_by_source=dict(champion=2))
    pool = dict(files=[('champion.pt', 'abc')], interval=4, per_role=1)
    event = dict(gen=12, first_episode_id=100, next_episode_id=103,
                 search=dict(roles={r: 1 for r in selfplay.ROLES}, labels=3, attempts=3, steps=1, seconds=1.))
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(seed=1)))
    (tmp_path / 'metrics.jsonl').write_text(json.dumps(event))
    labels = [dict(seed=deal_seed(1, i + P5_OFFSET), generation=12, role=r,
                   accepted=True, switched=False) for i, r in enumerate(selfplay.ROLES, 100)]
    path = tmp_path / 'search.jsonl'
    path.write_text('\n'.join(map(json.dumps, labels)))
    assert selfplay.audit(tmp_path, summary, pool)['labels'] == 3
    labels[0]['seed'] = 1 << 63
    path.write_text('\n'.join(map(json.dumps, labels)))
    with pytest.raises(ValueError, match='training deals'):
        selfplay.audit(tmp_path, summary, pool)
