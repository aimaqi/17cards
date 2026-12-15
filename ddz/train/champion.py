"""Verified, versioned pairs of deployable policies and full training checkpoints."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil

import torch

from ddz.eval.assets import digest
from ddz.nn.model import Model, load_arch_config
from ddz.train.checkpoint import load_checkpoint
from ddz.train.learner import Learner, LearnerConfig
from ddz.train.league import LeaguePool

CKPT = 'ckpt_latest.pt'
POLICY = 'policy_latest.pt'
RULE = 'classic_rob_v1'
MODES = ('shared', 'free')


def inspect_pair(path: Path, arch='large_v1') -> dict:
    """Require matching exports, recoverable optimizer/league data and finite tensors."""
    learner = Learner(Model(load_arch_config(arch)), LearnerConfig(), 'cpu')
    ck = load_checkpoint(path / CKPT, learner, rule_id=RULE)
    pol = torch.load(path / POLICY, map_location='cpu', weights_only=True)
    if ck.get('sample_device') != 'cuda' or not {'league', 'sample_rng', 'shuffle_rng'} <= ck.keys():
        raise ValueError('Expected a resumable CUDA checkpoint')
    if (ck['next_episode_id'] != ck['total_episodes'] + 1 or not math.isfinite(ck['adv_rms'])
            or pol['schema'] != 'ddz_policy_v1.2'
            or any(pol[k] != ck[k] for k in ('generation', 'total_rows', 'rule_id', 'rule_spec',
                                            'encoder_hash', 'arch_cfg'))):
        raise ValueError('Checkpoint metadata mismatch')
    policy = learner.publish()
    LeaguePool('cpu', seed=2026).load_state_dict(ck['league'], policy)
    expected = policy.state_dict()
    if expected.keys() != pol['model'].keys() or any(
            not torch.equal(v, pol['model'][k]) for k, v in expected.items()):
        raise ValueError('Checkpoint export mismatch')
    for group in [ck['model'], *ck['optimizer']['state'].values(),
                  *(a[2] for a in ck['league']['anchors'])]:
        if any(torch.is_tensor(t) and not t.isfinite().all() for t in group.values()):
            raise ValueError('Nonfinite checkpoint tensor')
    return dict(folder=path.name, generation=ck['generation'], rows=ck['total_rows'],
                plan=ck.get('training_plan'),
                episodes=ck['total_episodes'], checkpoint=digest(path / CKPT), policy=digest(path / POLICY))


def passes(scores: dict) -> bool:
    """Both means must be positive, with at least one positive lower bound."""
    if set(scores) != set(MODES):
        raise ValueError('Both auction modes required')
    for s in scores.values():
        lo, hi = s['ci95']
        if not all(math.isfinite(x) for x in (lo, hi, s['mean_diff'])) or lo > hi:
            raise ValueError('Invalid arena score')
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
