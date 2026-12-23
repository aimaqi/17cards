"""Publish a verified advisor snapshot separately from training and champion caches."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from filelock import FileLock
import torch

from ddz.train.arena import load_policy
from ddz.train.champion import RULE, atomic_json

ROOT = Path(__file__).resolve().parents[2]
HOME = Path('runs/p5-2/release')
BASE = Path('runs/p5-2/p5-139533/policy_latest.pt')
BASE_HASH = '722c89daceb06950c4c528f60e77c9fde161b7b1535809a4d27335868001624c'
FORMAT = 'ddz_advisor_release_v1'


def model_path(folder, key):
    if not isinstance(key, str) or not re.fullmatch('[0-9a-f]{64}', key):
        raise ValueError('Invalid release identifier')
    return folder / (key+'.pt')


def team_label(actor, label, generation, key):
    """Show the same stage and components on explicit and recommended loads."""
    parts = []
    farmer = getattr(actor, 'pair', None)
    landlord = getattr(actor, 'landlord_pair', None)
    if getattr(actor, 'auction', None) is not None:
        parts.append('叫抢加倍')
    if farmer is not None:
        parts.append('双农配合')
    if landlord is not None:
        parts.append('地主续攻' if landlord.regain_only else '地主出牌')
        if landlord.pressure is not None:
            parts.append('反炸风险预测')
    if getattr(actor, 'landlord_chain', False):
        parts.append({1: '地主连续进攻', 2: '地主连续进攻与反炸', 3: '地主留火箭反炸与连续进攻',
                      4: '地主留火箭反炸与二次夺权', 5: '地主留火箭、二次夺权与高倍让牌',
                      6: '地主留火箭与高倍夺权时机'}[actor.landlord_chain])
    if getattr(actor, 'bomb_pair', None) is not None:
        parts.append('中盘炸弹顺序' if actor.bomb_order_only else '中盘让牌与炸弹选择')
    if getattr(actor, 'bomb_guard', None) is not None:
        parts.append('中盘出炸复核')
    if getattr(actor, 'certified_close', False):
        parts.append('残局夺回牌权与收尾' if actor.recapture else '残局收尾')
    stage = 'P5-2 ' if key != BASE_HASH else ''
    if any(net is not None and net.control is not None for net in (farmer, landlord)):
        stage = 'P5-3 '
    suffix = ' · '.join(parts)
    return f'{stage}{label}  {suffix}  |  基础代数 {generation}  |  {key[:10]}'


def load_recommended(device, root=ROOT):
    """Verify exactly the bytes being loaded. Never initialize a random model."""
    folder = root/HOME
    errors = []
    candidates = []
    try:
        active = json.loads((folder/'active.json').read_text())
        if active['schema'] != FORMAT or active['base'] != BASE_HASH:
            raise ValueError('Unknown release format')
        for i, key in enumerate(active['policies']):
            candidates.append((model_path(folder, key), key, '推荐版' if not i else '上一验收版'))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        errors.append(str(exc))
    candidates.extend((root/path, BASE_HASH, 'P5 原冠军') for path in
                      (BASE, Path('runs/p5/pilot01/champion.pt')))
    for path, key, label in candidates:
        try:
            actor, meta = load_policy(path, device, expected_sha256=key)
            if meta['trained_rule'] != RULE or actor.cover != 'off':
                raise ValueError('Unexpected advisor settings')
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            errors.append(str(exc))
            continue
        if errors:
            print(f'  [提示] 推荐权重不可用，已切换至{label}并核对文件。')
        return actor, team_label(actor, label, meta['generation'], key)
    raise FileNotFoundError('找不到校验通过的推荐模型或 P5 冠军，请检查 runs/p5-2 目录。')


def check_trial(path, mode, key, *, opponent=None):
    from ddz.cli.arena import read_scores
    meta, _, _ = read_scores(path)
    against = opponent or BASE_HASH
    if (meta['mode'] != mode or meta['precision'] != 'fp32' or meta['search']
            or 'finish_guard_sha256' in meta['A'] or meta.get('matmul_precision') != 'highest'
            or meta['play_controller'] != 'per-seat' or meta['rule']['rule_id'] != RULE
            or meta['A']['sha256'] != key or meta['B']['sha256'] != against
            or meta.get('bid_controller') != ('both fixed H>=4/6/7' if mode == 'shared' else 'per-seat')
            or (mode == 'shared' and set(meta['seat_changes']) != {'landlord','farmer_up','farmer_down'})
            or meta['num_seeds'] < 10_000 or meta['resamples'] < 2000
            or meta['scores']['ci95'][0] <= 0 or any(
                item['ci95'][1] < 0 for item in meta['seat_changes'].values())):
        raise ValueError(f'Failed {mode} promotion check')
    return dict(folder=str(path), opponent=against, matches_sha256=meta['matches_sha256'], seeds=meta['num_seeds'],
                seed_list_sha256=meta['seed_list_sha256'], closing_sha256=meta.get('closing_sha256'),
                rocket_sha256=meta.get('rocket_sha256'),
                score=meta['scores']['mean_diff'],
                ci95=meta['scores']['ci95'])


def publish(policy, free, shared=None, *, root=ROOT, previous=None):
    """Only switch the recommendation after verifying trials and reloading the copy."""
    folder = root/HOME
    folder.mkdir(parents=True, exist_ok=True)
    cpu = torch.device('cpu')
    with FileLock(folder/'.publish.lock', timeout=0):
        base, _ = load_policy(root/BASE, cpu, expected_sha256=BASE_HASH)
        actor, meta = load_policy(policy, cpu)
        key = meta['sha256']
        if (meta['trained_rule'] != RULE or meta['schema'] != 'ddz_team_v3'
                or actor.cover != 'off' or meta['generation'] != 139533):
            raise ValueError('Wrong P5 release candidate')
        params = actor.state_dict()
        changed = {k for k, v in base.state_dict().items() if not torch.equal(v, params[k])}
        if any(not name.startswith('farmer_head.') for name in changed):
            raise ValueError('The P5 landlord or shared backbone changed')
        trials = {'free': check_trial(free, 'free', key)}
        if changed or actor.pair is not None or actor.landlord_pair is not None or actor.certified_close:
            if shared is None:
                raise ValueError('A PLAY update also requires a shared-bid match')
            trials['shared'] = check_trial(shared, 'shared', key)
        active = folder/'active.json'
        history = []
        if active.exists():
            old = json.loads(active.read_text())
            if old['schema'] != FORMAT or old['base'] != BASE_HASH:
                raise ValueError('Unexpected previous recommendation')
            history = [k for k in old['policies'] if k != key][:2]
        if previous is not None:
            if not history:
                raise ValueError('No previous recommendation to compare')
            previous_key = history[0]
            load_policy(model_path(folder, previous_key), cpu, expected_sha256=previous_key)
            trials['previous'] = check_trial(previous, 'free', key, opponent=previous_key)
        if actor.landlord_chain:
            from ddz import _ddz_search_cpp
            binary = sha256(Path(_ddz_search_cpp.__file__).read_bytes()).hexdigest()
            if any(trial.get('closing_sha256') != binary for trial in trials.values()):
                raise ValueError('The landlord closing engine differs from the trials')
        if actor.landlord_chain >= 3:
            from ddz.nn.closing import implementation_digest
            if any(trial.get('rocket_sha256') != implementation_digest(actor.landlord_chain) for trial in trials.values()):
                raise ValueError('The rocket planner differs from the trials')
        dest = model_path(folder, key)
        data = policy.read_bytes()
        if sha256(data).hexdigest() != key:
            raise ValueError('Candidate changed during verification')
        if not dest.exists():
            tmp = dest.with_suffix('.pt.tmp')
            tmp.write_bytes(data)
            tmp.replace(dest)
        load_policy(dest, cpu, expected_sha256=key)
        report = dict(schema=FORMAT, base=BASE_HASH, policy=key, trials=trials, source=str(policy))
        atomic_json(dest.with_suffix('.json'), report)
        atomic_json(active, dict(schema=FORMAT, base=BASE_HASH, policies=[key, *history]))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--free', type=Path, required=True)
    p.add_argument('--shared', type=Path)
    p.add_argument('--previous', type=Path, help='Also verify a free-bid match against the current recommendation')
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    print(json.dumps(publish(args.policy, args.free, args.shared, previous=args.previous), indent=2))


if __name__ == '__main__':
    main()
