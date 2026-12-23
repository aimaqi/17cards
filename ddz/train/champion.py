"""Verified, versioned pairs of deployable policies and full training checkpoints."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil

import torch

from ddz.eval.assets import digest
from ddz.nn.model import Model, load_arch_config
from ddz.nn.farmers import TeamPolicy
from ddz.nn.joint import DECISIONS, JointModel
from ddz.nn.landlord_focus import FocusedTeam
from ddz.train.checkpoint import load_checkpoint, save_checkpoint, save_policy_only
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan
from ddz.train.learner import Learner, LearnerConfig
from ddz.train.league import LeaguePool

CKPT = 'ckpt_latest.pt'
POLICY = 'policy_latest.pt'
RULE = 'classic_rob_v1'
MODES = ('shared', 'free')
JOINT_SEED = 42026
JOINT_SNAPSHOT = 8
FOCUS_SEED = 42027


def prepare_joint(path, team_path, critic_path, decay_gens, *, landlord_only=False):
    """Package the P3 or P4 starting actor and critic before the first PPO step."""
    sources = {}

    def read(key, file):
        data = file.read_bytes()
        sources[key] = dict(path=str(file), sha256=sha256(data).hexdigest())
        return torch.load(BytesIO(data), map_location='cpu', weights_only=True)

    team = read('team', team_path)
    ck = read('critic', critic_path)
    seed = FOCUS_SEED if landlord_only else JOINT_SEED
    torch.manual_seed(seed)
    model = JointModel(load_arch_config('large_v1'), landlord_only=landlord_only)
    if landlord_only:
        model.initialize_focus(team, ck)
    else:
        model.initialize(team, ck)
    generation = ck['generation']
    learner = Learner(model, LearnerConfig(lr=2e-5), 'cuda', seed=seed + 1)
    learner.adv_rms = float(ck['adv_rms'])
    learner.configure_plan(TrainingPlan(generation, 2e-5, 5e-6, decay_gens, .015,
                                        10. if landlord_only else 6., mask_value=True,
                                        high_value_weight=2. if landlord_only else 1.5))
    collector = Collector(1, 1, False, 'cuda', seed=seed + 2,
                          incremental_gru=True, cuda_graphs=True)
    league = LeaguePool('cuda', seed=seed, snapshot_interval=JOINT_SNAPSHOT)
    league.enable_long(256, 8)
    policy = learner.publish()
    league.add_anchor(policy, generation)
    save_checkpoint(path / CKPT, learner, RULE, generation, ck['next_episode_id'],
                    ck['total_rows'], ck['total_episodes'], ck['episodes_per_gen'],
                    extra=sources, collector=collector, league=league)
    save_policy_only(path / POLICY, policy, RULE, generation, ck['total_rows'])
    atomic_json(path / 'sources.json', sources)


def inspect_pair(path: Path, arch='large_v1') -> dict:
    """Require matching exports, recoverable optimizer/league data and finite tensors."""
    pol = torch.load(path / POLICY, map_location='cpu', weights_only=True)
    focus = pol['schema'] == FocusedTeam.schema
    joint = focus or pol['schema'] == TeamPolicy.schema
    cfg = load_arch_config(arch)
    model = JointModel(cfg, landlord_only=focus) if joint else Model(cfg)
    learner = Learner(model, LearnerConfig(), 'cpu')
    ck = load_checkpoint(path / CKPT, learner, rule_id=RULE)
    if ck.get('sample_device') != 'cuda' or not {'league', 'sample_rng', 'shuffle_rng'} <= ck.keys():
        raise ValueError('Expected a resumable CUDA checkpoint')
    if (ck['next_episode_id'] != ck['total_episodes'] + 1 or not math.isfinite(ck['adv_rms'])
            or pol['schema'] != (model.actor.schema if joint else 'ddz_policy_v1.2')
            or pol.get('farmer_cover', 'off') != 'off'
            or any(pol[k] != ck[k] for k in ('generation', 'total_rows', 'rule_id', 'rule_spec',
                                            'encoder_hash', 'arch_cfg'))):
        raise ValueError('Checkpoint metadata mismatch')
    policy = learner.publish()
    league = (LeaguePool('cpu', seed=FOCUS_SEED if focus else JOINT_SEED, snapshot_interval=JOINT_SNAPSHOT)
              if joint else LeaguePool('cpu', seed=2026))
    league.load_state_dict(ck['league'], policy)
    expected = policy.state_dict()
    if expected.keys() != pol['model'].keys() or any(
            not torch.equal(v, pol['model'][k]) for k, v in expected.items()):
        raise ValueError('Checkpoint export mismatch')
    for group in [ck['model'], *ck['optimizer']['state'].values(),
                  *(a[2] for a in ck['league']['anchors'])]:
        if any(torch.is_tensor(t) and not t.isfinite().all() for t in group.values()):
            raise ValueError('Nonfinite checkpoint tensor')
    return dict(folder=path.name, generation=ck['generation'], rows=ck['total_rows'],
                plan=ck.get('training_plan'), joint=joint, **({'landlord_only': True} if focus else {}),
                episodes=ck['total_episodes'], checkpoint=digest(path / CKPT), policy=digest(path / POLICY))


def audit_joint_update(source, candidate):
    """Check the frozen actor and every specialist output, independently of optimizer logs."""
    def weights(path):
        return torch.load(path / CKPT, map_location='cpu', weights_only=True, mmap=True)['model']

    old, new = weights(source), weights(candidate)
    if old.keys() != new.keys():
        raise ValueError('Incompatible joint updates')
    focus = 'actor.landlord_head.tactics.net.2.weight' in old
    trainable = ('actor.landlord_head.', 'critic_head.') + (() if focus else ('actor.farmer_head.',))
    for key in old:
        if not key.startswith(trainable):
            if not torch.equal(old[key], new[key]):
                raise ValueError(f'Frozen parameter changed: {key}')
    norms = {}
    other = (('actor.landlord_head.tactics.net.2.weight', ['tactic_' + k for k in DECISIONS[:3]])
             if focus else ('actor.farmer_head.score.6.weight', DECISIONS[3:]))
    for key, labels in [('actor.landlord_head.out.weight', DECISIONS[:3]), other]:
        delta = (new[key] - old[key]).norm(dim=1).tolist()
        norms.update(zip(labels, delta, strict=True))
    key = 'critic_head.out.weight'
    norms['critic'] = (new[key] - old[key]).norm().item()
    if not all(math.isfinite(v) and v > 0 for v in norms.values()):
        raise ValueError('Missing or nonfinite joint update')
    return norms


def passes(scores: dict) -> bool:
    """Both means must be positive, with at least one positive lower bound."""
    if set(scores) != set(MODES):
        raise ValueError('Both auction modes required')
    for s in scores.values():
        lo, hi = s['ci95']
        if not all(math.isfinite(x) for x in (lo, hi, s['mean_diff'])) or lo > hi:
            raise ValueError('Invalid arena score')
    # For P4-2 compare the hands already at 4x when the landlord first acts.
    # Ending multiplier depends on both players' decisions and would bias selection.
    for entry in scores.values():
        high = entry.get('high')
        if high is not None and high['count'] >= 2:
            lo, hi = high['ci95']
            if not all(math.isfinite(x) for x in (lo, hi, high['mean_diff'])) or lo > hi:
                raise ValueError('Invalid high multiplier score')
            if hi < 0:
                return False
    # Joint candidates must also avoid clear regressions when replacing just one seat.
    roles = scores['shared'].get('seat_changes')
    if roles is not None:
        if set(roles) != {'landlord', 'farmer_up', 'farmer_down'}:
            raise ValueError('Incomplete joint role evaluation')
        for result in roles.values():
            lo, hi = result['ci95']
            if not all(math.isfinite(x) for x in (lo, hi, result['mean_diff'])) or lo > hi:
                raise ValueError('Invalid joint role score')
        if any(s['ci95'][1] < 0 for s in roles.values()):
            return False
    return (all(s['mean_diff'] > 0 for s in scores.values())
            and any(s['ci95'][0] > 0 for s in scores.values()))


def atomic_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def verify(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f'Checkpoint SHA-256 mismatch for {path}')


def checked(root, record):
    name = record['folder']
    if not name or Path(name).name != name or name == '..':
        raise ValueError('Bad snapshot directory')
    path = root / name
    verify(path / CKPT, record['checkpoint'])
    verify(path / POLICY, record['policy'])
    return path


def export_pair(root, record, destination):
    """Copy to a fresh directory, never overwrite the training branch."""
    source = checked(root, record)
    destination.mkdir(parents=True, exist_ok=False)
    for filename, key in ((CKPT, 'checkpoint'), (POLICY, 'policy')):
        shutil.copyfile(source / filename, destination / filename)
        verify(destination / filename, record[key])


def publish(root, state):
    """state.json commits the pair. champion.pt is a replaceable advisor cache."""
    current = state['champions'][-1]
    path = checked(root, current)
    target = root / 'champion.pt'
    replace = not target.exists() or digest(target) != current['policy']
    if replace:
        temp = root / 'champion.pt.tmp'
        shutil.copyfile(path / POLICY, temp)
        verify(temp, current['policy'])
    atomic_json(root / 'state.json', state)
    if replace:
        temp.replace(target)


def decide(root, state, challenge, confirmation):
    pending = state['pending']
    promote = passes(challenge)
    if promote:
        promote = passes(confirmation)
    elif confirmation is not None:
        raise ValueError('Unexpected confirmation')
    record = pending['candidate']
    checked(root, record)
    event = dict(action='promote' if promote else 'retain', incumbent=state['champions'][-1],
                 challenge=challenge, confirmation=confirmation, **pending)
    updated = dict(state, pending=None, completed=state['completed'] + 1, latest=record,
                   history=[*state['history'], event],
                   champions=state['champions'] + ([record] if promote else []))
    publish(root, updated)
    return updated


def rollback(root, state):
    if state['pending'] or len(state['champions']) < 2:
        raise ValueError('Rollback requires a previous champion and no pending evaluation')
    stack = state['champions']
    event = dict(action='rollback', incumbent=stack[-1], restored=stack[-2])
    updated = dict(state, champions=stack[:-1], history=[*state['history'], event])
    publish(root, updated)
    return updated
