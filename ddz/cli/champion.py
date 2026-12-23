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


def initialize(root, source, hours, offset, seeds, decay_gens, team=None, pilot_gens=64, landlord_only=False,
               p5=None):
    if (not 0 <= hours <= 24 or pilot_gens < 1 or seeds < 2 or decay_gens < 2
            or offset < 0 or offset + 3 * seeds * (1 + 4 * hours) > 2**62):
        raise ValueError('Invalid duration, decay or development seed range')
    # Always copy into a new directory. Validate AFTER copying both files.
    start = root / 'start'
    start.mkdir()
    if landlord_only:
        ch.inspect_pair(source)
        ch.prepare_joint(start, source / ch.POLICY, source / ch.CKPT, decay_gens, landlord_only=True)
    elif team:
        ch.prepare_joint(start, team, source / ch.CKPT, decay_gens)
    else:
        for name in (ch.CKPT, ch.POLICY):
            shutil.copyfile(source / name, start / name)
    record = ch.inspect_pair(start)
    old = record['plan']
    if record['joint'] and (not old or old['decay_gens'] != decay_gens):
        raise ValueError('Continue a joint branch with its original --decay-gens')
    same_schedule = record['joint'] or (old and (old['lr'], old['lr_final'], old['decay_gens'])
                                        == (.0001, .00004, decay_gens))
    state = dict(schema=SCHEMA, start=record, latest=record, champions=[record], completed=0,
                 origin=old['start'] if same_schedule else record['generation'],
                 history=[], pending=None, offset=offset, seeds=seeds, decay_gens=decay_gens,
                 stages=[dict(gens=pilot_gens)] + [dict(seconds=900)] * (4 * hours))
    if p5:
        if (not record['joint'] or record.get('landlord_only') or record['policy'] != p5['policy']
                or record['checkpoint'] != p5['checkpoint']):
            raise ValueError('Expected a verified joint champion pair')
        state['p5'] = p5
    ch.publish(root, state)
    return state


def prepare_p5(root, args):
    from ddz.train.selfplay import teacher_info
    registry = args.p5_from.resolve()
    old = json.loads((registry / 'state.json').read_text())
    if (old['schema'] != SCHEMA or old.get('p5') or args.team or args.landlord_only
            or not 1 <= args.per_role <= 64 or args.search_interval < 1):
        raise ValueError('Expected a P4 joint registry and valid search budget')
    incumbent = old['champions'][-1]
    source = ch.checked(registry, incumbent)
    ch.verify(registry / 'champion.pt', incumbent['policy'])
    archive = []
    for i, r in enumerate(old['champions'][:-1][-3:]):
        path = ch.checked(registry, r)
        name = f'historical-{i}.pt'
        shutil.copyfile(path / ch.POLICY, root / name)
        ch.verify(root / name, r['policy'])
        archive.append(dict(file=name, policy=r['policy'], generation=r['generation']))
    return source, dict(policy=incumbent['policy'], checkpoint=incumbent['checkpoint'],
                        archive=archive, interval=args.search_interval, per_role=args.per_role,
                        teacher=teacher_info())


def stage_pool(root, state):
    p5 = state['p5']
    files = [(str(root / r['file']), r['policy']) for r in p5['archive']]
    files += [(str(root / r['folder'] / ch.POLICY), r['policy']) for r in state['champions']]
    # Keep the P4 baseline and the three latest other champions.
    baseline = files[len(p5['archive'])]
    return dict(files=[baseline] + [f for f in files if f != baseline][-3:],
                **{key: p5[key] for key in ('interval', 'per_role', 'teacher')})


def report(root, state):
    """Show committed stages only. Exclude interrupted attempts and pending matches."""
    start, last = state['start'], state['latest']
    print(f"已完成 {state['completed']}/{len(state['stages'])} 段，"
          f"训练至第 {last['generation']} 代，冠军第 {state['champions'][-1]['generation']} 代")
    print(f"新增 {last['generation']-start['generation']:,} 代，"
          f"{last['episodes']-start['episodes']:,} 局，{last['rows']-start['rows']:,} 条样本")
    if state['pending']:
        print(f"第 {state['pending']['candidate']['generation']} 代待完成评测")
    if state.get('p5'):
        from collections import Counter
        totals = Counter()
        for event in state['history']:
            if event['action'] == 'rollback':
                continue
            folder = root / event['candidate']['folder']
            trial = json.loads((folder / 'trial.json').read_text())
            search = trial['search']
            totals.update({k: search[k] for k in ('steps', 'labels', 'accepted_changes', 'improved')})
            totals.update(champion=trial['frozen_seats_by_source']['champion'])
        print(f"历史冠军出场 {totals['champion']:,} 席，搜索蒸馏 {totals['steps']:,} 次，"
              f"有效标签 {totals['labels']:,} 条，其中改招 {totals['accepted_changes']:,} 条，"
              f"同牌结算增分 {totals['improved']:,} 条")
    for event in state['history'][-5:]:
        if event['action'] == 'rollback':
            print(f"回退至第 {event['restored']['generation']} 代")
            continue
        action = '晋级' if event['action'] == 'promote' else '保留原冠军'
        scores = event['challenge']
        print(f"第 {event['candidate']['generation']} 代挑战分差  "
              f"统一叫抢 {scores['shared']['mean_diff']:+.5f}  "
              f"各自叫抢 {scores['free']['mean_diff']:+.5f}  {action}")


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
    joint = previous.get('joint', False)
    if state.get('p5'):
        pool = stage_pool(root, state)
        ch.atomic_json(path / 'pool.json', pool)
        cmd += ['--p5', str(path / 'pool.json')]
    focus = previous.get('landlord_only', False)
    if focus:
        cmd += ['--landlord-only', '--landlord-anchor']
    if joint:
        seed = ch.FOCUS_SEED if focus else ch.JOINT_SEED
        cmd += ['--joint', '--seed', str(seed), '--snapshot-interval', str(ch.JOINT_SNAPSHOT),
                '--entropy-coef', '0.002']
    elif not i:
        cmd += ['--lr', '0.0001', '--lr-final', '0.00004', '--lr-decay-gens', str(state['decay_gens']),
                '--kl-stop', '0.015', '--no-mask-value', '--high-value-weight', '1', '--teacher-coef', '0']
    if 'gens' in stage:
        cmd += ['--max-gens', str(previous['generation'] + stage['gens'])]
    else:
        cmd += ['--max-hours', str(stage['seconds'] / 3600)]
    print(f"[Train] {i+1}/{len(state['stages'])} from gen={previous['generation']} -> {path}", flush=True)
    print(f"[Train] 实时进度可在另一个 WSL 窗口查看  tail -f '{path / 'train.log'}'", flush=True)
    with (path / 'train.log').open('x') as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
    summary = trial_report.trial(path, 0.)
    candidate = ch.inspect_pair(path)
    totals = summary['totals']
    plan = summary['training_plan']
    if state.get('p5'):
        from ddz.train.selfplay import audit
        summary['search'] = audit(path, summary, pool)
        print(f"[P5] {summary['search']}", flush=True)
    if joint:
        summary['diagnostics']['update_norms'] = ch.audit_joint_update(source, path)
        counts = summary['diagnostics']['joint_decisions']
        if focus:
            flags = summary['diagnostics']['landlord_focus']
            valid_counts = (sum(counts.values()) == totals['rows'] and min(flags.values()) > 0
                            and all(counts[k] == 0 for k in ch.DECISIONS[3:]))
        else:
            valid_counts = set(counts) == set(ch.DECISIONS) and min(counts.values()) > 0
        valid_plan = (plan == previous['plan'] and totals['opt_steps'] > 0 and valid_counts
                      and candidate.get('landlord_only', False) == focus)
    else:
        valid_plan = (plan['lr'] == .0001 and plan['lr_final'] == .00004
                      and plan['kl_stop'] == .015 and not plan['teacher_coef']
                      and not plan['mask_value'] and plan['high_value_weight'] == 1)
    if (summary['resume_sha256'] != previous['checkpoint'] or summary['policy_sha256'] != candidate['policy']
            or summary['last_generation'] != candidate['generation']
            or summary['first_generation'] != previous['generation'] + 1
            or candidate['rows'] != previous['rows'] + totals['rows']
            or candidate['episodes'] != previous['episodes'] + totals['episodes']
            or totals['wall_s'] + 2 < stage.get('seconds', 0)
            or '[Signal ' in (path / 'train.log').read_text()
            or totals['generations'] != stage.get('gens', totals['generations'])
            or plan != candidate['plan'] or plan['start'] != state['origin'] or not valid_plan
            or candidate['joint'] != joint or plan['decay_gens'] != state['decay_gens']):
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
        if candidate.get('landlord_only'):
            from ddz.cli import bench_landlord
            auction = 'fixed' if mode == 'shared' else 'native'
            scores[mode] = bench_landlord.compare_landlords(
                root, folder, a, b, candidate, opponent, auction, offset, seeds)
            continue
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
        if mode == 'shared' and candidate.get('joint'):
            scores[mode]['seat_changes'] = {role: dict(mean_diff=v['mean_diff'], ci95=v['ci95'])
                                            for role, v in meta['seat_changes'].items()}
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


def extend(root, state, hours, gens):
    """Continue the learner's latest completed stage with unused development seeds."""
    if not state['latest'].get('joint'):
        raise ValueError('Only joint runs support extend')
    if state['pending'] or state['completed'] != len(state['stages']):
        left = len(state['stages']) - state['completed']
        script = 'p5_selfplay' if state.get('p5') else 'p4_joint'
        raise ValueError(f'已有 {left} 个阶段未完成，本次未追加。请执行 bash tools/{script}.sh {root.name} resume')
    if hours is not None and 1 <= hours <= 24:
        more = [dict(seconds=900)] * (4 * hours)
    elif gens is not None and gens > 0:
        more = [dict(gens=gens)]
    else:
        raise ValueError('Expected 1 to 24 hours or a positive generation count')
    stages = state['stages'] + more
    if state['offset'] + 3 * state['seeds'] * len(stages) > 2**62:
        raise ValueError('Development seeds exhausted')
    updated = dict(state, stages=stages)
    ch.publish(root, updated)
    return updated


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, help='Dedicated experiment directory')
    sub = p.add_subparsers(dest='command', required=True)
    new = sub.add_parser('start')
    new.add_argument('--source', type=Path, default=Path('runs/p1/start'))
    new.add_argument('--p5-from', type=Path, help='Start P5 from a P4 joint champion registry')
    new.add_argument('--per-role', type=int, default=8)
    new.add_argument('--search-interval', type=int, default=64)
    mode = new.add_mutually_exclusive_group()
    mode.add_argument('--landlord-only', action='store_true', help='Train only landlord play from a P4 pair')
    mode.add_argument('--team', type=Path, help='Prepare a P3 team with the critic from --source')
    new.add_argument('--pilot-gens', type=int, default=64)
    new.add_argument('--hours', type=int, default=2, help='15-minute blocks after pilot, 0 for pilot only')
    new.add_argument('--decay-gens', type=int, default=5000)
    new.add_argument('--offset', type=int, default=60_000_000)
    new.add_argument('--seeds', type=int, default=2048)
    duration = sub.add_parser('extend').add_mutually_exclusive_group(required=True)
    duration.add_argument('--hours', type=int)
    duration.add_argument('--gens', type=int)
    for command in ('resume', 'rollback', 'status', 'report', 'repair'):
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
    if args.command == 'report':
        report(root, json.loads((root / 'state.json').read_text()))
        return
    with FileLock(root / '.lock', timeout=0):
        if args.command == 'start':
            p5 = None
            if args.p5_from:
                args.source, p5 = prepare_p5(root, args)
            state = initialize(root, args.source, args.hours, args.offset, args.seeds, args.decay_gens,
                               args.team, args.pilot_gens, args.landlord_only, p5)
        else:
            state = json.loads((root / 'state.json').read_text())
            if state['schema'] != SCHEMA:
                raise ValueError('Unsupported champion state')
        if args.command == 'extend':
            state = run(root, extend(root, state, args.hours, args.gens))
        elif args.command == 'rollback':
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
