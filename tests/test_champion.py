import json
from pathlib import Path

import pytest
import torch

from ddz.cli import champion as cli
from ddz.nn.model import Model, load_arch_config
from ddz.train import champion as ch
from ddz.train.checkpoint import save_checkpoint, save_policy_only
from ddz.train.collector import Collector
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner, LearnerConfig


def result(shared=.1, free=.2, lo=.01):
    return {name: dict(mean_diff=mean, ci95=[low, .5])
            for name, mean, low in [('shared', shared, lo), ('free', free, -.1)]}


def make_pair(root, gen):
    folder = root / f'gen{gen}'
    folder.mkdir()
    for key in (ch.CKPT, ch.POLICY):
        (folder / key).write_bytes(f'{key}-{gen}'.encode())
    return dict(folder=folder.name, generation=gen, policy=ch.digest(folder / ch.POLICY),
                checkpoint=ch.digest(folder / ch.CKPT))


def initial(root):
    start = make_pair(root, 10)
    candidate = make_pair(root, 20)
    state = dict(schema=cli.SCHEMA, champions=[start], start=start, latest=start,
                 history=[], pending=dict(candidate=candidate), completed=0,
                 offset=200, seeds=64, stages=[{}])
    ch.publish(root, state)
    return state


def test_gate_rejects_mixed_weak_or_invalid_results():
    assert ch.passes(result())
    assert not ch.passes(result(free=0))
    assert not ch.passes(result(lo=0))
    assert not ch.passes(result(free=-.02))
    for bad in ({}, result(float('nan')), result(lo=float('-inf')), result(lo=1)):
        with pytest.raises(ValueError):
            ch.passes(bad)


def test_two_rounds_rollback_export_and_repair(tmp_path, monkeypatch):
    state = initial(tmp_path)
    calls = []

    def win(root, a, b, offset, seeds, label):
        calls.append((a['generation'], b['generation'], offset, seeds))
        return result()

    monkeypatch.setattr(cli, 'match', win)
    state = cli.run(tmp_path, state)
    assert calls == [(20, 10, 200, 64), (20, 10, 264, 128)]
    state['pending'] = dict(candidate=make_pair(tmp_path, 30))
    state = cli.evaluate(tmp_path, state)
    assert calls[2:] == [(30, 20, 392, 64), (30, 10, 456, 128)]
    target = tmp_path / 'champion.pt'
    assert ch.digest(target) == state['latest']['policy']
    target.write_bytes(b'damaged')
    cli.main([str(tmp_path), 'repair'])
    assert ch.digest(target) == state['latest']['policy']
    state = ch.rollback(tmp_path, state)
    assert state['latest']['generation'] == 30
    assert state['champions'][-1]['generation'] == 20
    dest = tmp_path / 'restored'
    cli.main([str(tmp_path), 'export', str(dest)])
    assert (dest / ch.CKPT).read_bytes() == b'ckpt_latest.pt-20'
    assert (dest / ch.POLICY).read_bytes() == target.read_bytes()
    with pytest.raises(FileExistsError):
        ch.export_pair(tmp_path, state['start'], dest)
    state = ch.rollback(tmp_path, state)
    assert ch.digest(target) == state['start']['policy']
    with pytest.raises(ValueError):
        ch.rollback(tmp_path, state)


@pytest.mark.parametrize('challenge,confirm', [(result(free=-.1), None), (result(), result(lo=-.1))])
def test_retains_both_champion_files_on_rejection(tmp_path, challenge, confirm):
    state = ch.decide(tmp_path, initial(tmp_path), challenge, confirm)
    assert state['latest']['generation'] == 20
    assert ch.digest(tmp_path / 'champion.pt') == state['start']['policy']
    assert state['champions'] == [state['start']]
    ch.checked(tmp_path, state['start'])


def test_damaged_pair_cannot_be_promoted_or_restored(tmp_path):
    state = initial(tmp_path)
    (tmp_path / 'gen20' / ch.CKPT).write_bytes(b'broken')
    with pytest.raises(ValueError, match='SHA-256'):
        ch.decide(tmp_path, state, result(), result())
    assert json.loads((tmp_path / 'state.json').read_text()) == state
    assert ch.digest(tmp_path / 'champion.pt') == state['start']['policy']


def test_pending_evaluation_retried_without_training(tmp_path, monkeypatch):
    state = initial(tmp_path)
    def interrupt(*args):
        raise RuntimeError('interrupted')
    monkeypatch.setattr(cli, 'match', interrupt)
    with pytest.raises(RuntimeError):
        cli.run(tmp_path, state)
    assert json.loads((tmp_path / 'state.json').read_text()) == state
    monkeypatch.setattr(cli, 'train_stage', interrupt)
    monkeypatch.setattr(cli, 'match', lambda *args: result())
    cli.main([str(tmp_path), 'resume'])
    assert json.loads((tmp_path / 'state.json').read_text())['completed'] == 1
    cli.main([str(tmp_path), 'resume'])


def test_real_export_verification(tmp_path):
    learner = Learner(Model(load_arch_config('small_v1')), LearnerConfig(), 'cpu')
    league = LeaguePool('cpu', seed=2026)
    league.add_anchor(learner.publish(), generation=10)
    save_checkpoint(tmp_path / ch.CKPT, learner, ch.RULE, 10, 101, 4000, 100, 10,
                    collector=Collector(1, 2, False, 'cpu'), league=league)
    raw = torch.load(tmp_path / ch.CKPT, weights_only=True)
    raw['sample_device'] = 'cuda'
    torch.save(raw, tmp_path / ch.CKPT)
    p = tmp_path / ch.POLICY
    save_policy_only(p, learner.publish(), ch.RULE, 10, 4000)
    assert ch.inspect_pair(tmp_path, 'small_v1')['generation'] == 10
    altered = torch.load(p, weights_only=True)
    next(iter(altered['model'].values())).zero_()
    torch.save(altered, p)
    with pytest.raises(ValueError, match='export'):
        ch.inspect_pair(tmp_path, 'small_v1')
