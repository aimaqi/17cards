"""Run a bounded WSL decay experiment with a separate, rollback-capable champion."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from filelock import FileLock
import torch

from ddz.cli import arena, trial_report
from ddz.train import champion as ch
from ddz.train.arena import DEV_BASE

SCHEMA = 'ddz_champions_v1'


def initialize(root, source, hours, offset, seeds, decay_gens):
    if (hours <= 0 or not hours <= 24 or seeds < 2 or decay_gens < 2
            or offset < 0 or offset + 3 * seeds * (1 + 4 * hours) > 2**62):
        raise ValueError('Invalid duration, decay or development seed range')
    # Always copy into a new directory. Validate AFTER copying both files.
    start = root / 'start'
    start.mkdir()
    for name in (ch.CKPT, ch.POLICY):
        shutil.copyfile(source / name, start / name)
    record = ch.inspect_pair(start)
    old = record['plan']
    same_schedule = old and (old['lr'], old['lr_final'], old['decay_gens']) == (.0001, .00004, decay_gens)
    state = dict(schema=SCHEMA, start=record, latest=record, champions=[record], completed=0,
                 origin=old['start'] if same_schedule else record['generation'],
                 history=[], pending=None, offset=offset, seeds=seeds, decay_gens=decay_gens,
                 stages=[dict(gens=64)] + [dict(seconds=900)] * (4 * hours))
    ch.publish(root, state)
    return state


def train_stage(root, state):
    i = state['completed']
    previous = state['latest']
    source = ch.checked(root, previous)
    path = Path(tempfile.mkdtemp(prefix=f'stage{i:02d}-', dir=root))
    stage = state['stages'][i]
    cmd = [sys.executable, '-u', '-m', 'ddz.cli.train', '--device', 'cuda', '--arch', 'large_v1',
           '--rule', ch.RULE, '--config', 'configs/local_5080.yaml', '--cuda-graphs',
           '--no-skip-forced', '--no-compile', '--deterministic', '--eval-interval', '0',
           '--archive-interval', '0', '--save-interval', '200', '--resume', str(source / ch.CKPT),
           '--run-dir', str(path)]
    if not i:
        cmd += ['--lr', '0.0001', '--lr-final', '0.00004', '--lr-decay-gens', str(state['decay_gens']),
                '--kl-stop', '0.015', '--no-mask-value', '--high-value-weight', '1', '--teacher-coef', '0']
    if 'gens' in stage:
        cmd += ['--max-gens', str(previous['generation'] + stage['gens'])]
    else:
        cmd += ['--max-hours', str(stage['seconds'] / 3600)]
    print(f"[Train] {i+1}/{len(state['stages'])} from gen={previous['generation']} -> {path}", flush=True)
    with (path / 'train.log').open('x') as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
    summary = trial_report.trial(path, 0.)
    candidate = ch.inspect_pair(path)
    totals = summary['totals']
    plan = summary['training_plan']
    if (summary['resume_sha256'] != previous['checkpoint'] or summary['policy_sha256'] != candidate['policy']
            or summary['last_generation'] != candidate['generation']
            or summary['first_generation'] != previous['generation'] + 1
            or candidate['rows'] != previous['rows'] + totals['rows']
            or candidate['episodes'] != previous['episodes'] + totals['episodes']
            or totals['wall_s'] + 2 < stage.get('seconds', 0)
            or '[Signal ' in (path / 'train.log').read_text()
            or totals['generations'] != stage.get('gens', totals['generations'])
            or plan != candidate['plan'] or plan['start'] != state['origin'] or plan['lr'] != .0001
            or plan['lr_final'] != .00004 or plan['decay_gens'] != state['decay_gens']
            or plan['kl_stop'] != .015 or plan['teacher_coef'] or plan['mask_value']
            or plan['high_value_weight'] != 1):
        raise ValueError(f'Incomplete or mismatched training stage in {path}')
    ch.atomic_json(path / 'trial.json', summary)
    pending = dict(candidate=candidate, stage=i, seconds=totals['wall_s'],
                   kl_stops=totals['kl_early_stopped'], lr=summary['diagnostics']['last_lr'])
    updated = dict(state, pending=pending)
    ch.atomic_json(root / 'state.json', updated)
    return updated


def match(root, candidate, opponent, offset, seeds, label):
    a, b = (ch.checked(root, r) / ch.POLICY for r in (candidate, opponent))
    dest = Path(tempfile.mkdtemp(prefix=label+'-', dir=a.parent))
    scores = {}
    for mode in ch.MODES:
        folder = dest / mode
        arena.main(['--a', str(a), '--b', str(b), '--mode', mode, '--device', 'cuda', '--fp32',
                    '--offset', str(offset), '--num-seeds', str(seeds), '--batch-seeds', '128',
                    '--resamples', '2000', '--out', str(folder)])
        meta, _, _ = arena.read_scores(folder)
        if (meta['A']['sha256'] != candidate['policy'] or meta['B']['sha256'] != opponent['policy']
                or meta['first_seed'] != DEV_BASE + offset or meta['num_seeds'] != seeds
                or meta['mode'] != mode or meta['precision'] != 'fp32' or meta['search']):
            raise ValueError('Arena inputs changed')
        scores[mode] = dict(mean_diff=meta['scores']['mean_diff'], ci95=meta['scores']['ci95'],
                            folder=str(folder.relative_to(root.resolve())), offset=offset, seeds=seeds,
                            matches_sha256=meta['matches_sha256'])
    return scores


def evaluate(root, state):
    n = state['seeds']
    offset = state['offset'] + state['completed'] * 3 * n
    candidate = state['pending']['candidate']
    challenge = match(root, candidate, state['champions'][-1], offset, n, 'challenge')
    confirmation = None
    if ch.passes(challenge):
        confirmation = match(root, candidate, state['start'], offset + n, 2*n, 'confirm')
    state = ch.decide(root, state, challenge, confirmation)
    print(f"[Decision] gen={candidate['generation']} {state['history'][-1]['action']} "
          f"champion={state['champions'][-1]['generation']}", flush=True)
    return state


def run(root, state):
    while state['completed'] < len(state['stages']):
        if not state['pending']:
            state = train_stage(root, state)
        state = evaluate(root, state)
    return state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='Dedicated experiment directory')
    sub = p.add_subparsers(dest='command', required=True)
    new = sub.add_parser('start')
    new.add_argument('--source', type=Path, default=Path('runs/p1/start'))
    new.add_argument('--hours', type=int, default=2, help='15-minute blocks after the first 64 generations')
    new.add_argument('--decay-gens', type=int, default=5000)
    new.add_argument('--offset', type=int, default=60_000_000)
    new.add_argument('--seeds', type=int, default=2048)
    for command in ('resume', 'rollback', 'status', 'repair'):
        sub.add_parser(command)
    sub.add_parser('export').add_argument('destination', type=Path)
    args = p.parse_args(argv)
    root = args.root.resolve()
    torch.set_num_threads(1)
    if args.command == 'start':
        root.mkdir(exist_ok=False, parents=True)
    elif not (root / 'state.json').is_file():
        p.error('Expected an existing champion run')
    if args.command == 'status':
        print((root / 'state.json').read_text())
        return
    with FileLock(root / '.lock', timeout=0):
        if args.command == 'start':
            state = initialize(root, args.source, args.hours, args.offset, args.seeds, args.decay_gens)
        else:
            state = json.loads((root / 'state.json').read_text())
            if state['schema'] != SCHEMA:
                raise ValueError('Unsupported champion state')
        if args.command == 'rollback':
            state = ch.rollback(root, state)
        elif args.command == 'export':
            ch.export_pair(root, state['champions'][-1], args.destination)
        else:
            ch.publish(root, state)
            if args.command in ('start', 'resume'):
                state = run(root, state)
        print(f"[Champion] {root} {state['champions'][-1]}", flush=True)


if __name__ == '__main__':
    main()
