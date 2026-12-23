"""Independent duplicate-deal challenge for frozen P4-8 candidates, with an atomic winner pointer."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil

import torch

from ddz.cli.bench_styles import MatchedSearch, TablePolicy, TEAMS, high_deals, summarize
from ddz.cli.search_arena import play
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.watchdog import TimedSearch
from ddz.train.arena import load_policy

ROOT = Path('runs/p4-8/league')
POLICY = Path('runs/p4/pilot01/champion.pt')
ARMS = ('none', 'incumbent', 'candidate')


def current(root):
    path = root/'champion.json'
    if not path.exists():
        return dict(profile='landlord4')
    return json.loads(path.read_text())


def profile(root, entry):
    cfg = load_search_profile(entry['profile'])
    if entry['profile'] == 'landlord8':
        model = root/entry['model']
        if digest(model) != entry['sha256']:
            raise ValueError('Changed champion weights')
        cfg = replace(cfg, payoff_model=str(model.resolve()))
    return cfg


def gate(stats, farmer_mismatches, faults):
    all_games = stats['all']
    old, new = all_games['incumbent'], all_games['candidate']
    # One bootstrap observation per distinct deal, averaging opponent teams.
    checks = dict(positive_lower_bound=all_games['change']['ci95'][0] > 0,
                  teams=all(stats[t]['change']['mean_diff'] >= 0 for t in TEAMS),
                  heavy_losses=new['loss_32'] <= old['loss_32'],
                  tail=new['worst_decile'] >= old['worst_decile'],
                  farmers=farmer_mismatches == 0, reliable=faults == 0)
    return dict(promote=all(checks.values()), checks=checks)


def commit(root, folder, report):
    chosen = report['candidate'] if report['promote'] else report['incumbent']
    (folder/'summary.json').write_text(json.dumps(dict(report, selected=chosen), indent=2, allow_nan=False))
    tmp = folder/'winner.tmp'
    tmp.write_text(json.dumps(chosen, indent=2))
    tmp.replace(root/'champion.json')


def challenge(root, candidate, count, device):
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((root/'league.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        number = 1+max((int(f.name.split('-')[1]) for f in root.glob('round-[0-9]*')), default=0)
        folder = root/f'round-{number:04d}'
        # Disjoint from normal benchmark offsets, below the reserved blind range.
        offset = (1 << 60) + number*1_000_000
        if not 12 <= count <= 10000 or offset+1_000_000 >= 1 << 62:
            raise ValueError('Invalid challenge size or exhausted seed range')
        folder.mkdir()
        copy = folder/'candidate.pt'
        shutil.copyfile(candidate, copy)
        entries = dict(incumbent=current(root), candidate=dict(profile='landlord8',
                       model=str(copy.relative_to(root)), sha256=digest(copy)))
        actor, meta = load_policy(POLICY, torch.device('cpu'))
        profiles = {k: profile(root, v) for k,v in entries.items()}
        workers = {k: stack.enter_context(TimedSearch(actor, cfg, device)) for k,cfg in profiles.items()}
        net, other = load_policy(POLICY, torch.device(device))
        if meta != other:
            raise ValueError('Champion changed during challenge')
        pure = SearchPolicy(net, load_search_profile('none'), device=device)
        pure.warmup()
        farmers = {t: DouZero(t, device) for t in TEAMS[1:]}
        log = stack.enter_context((folder/'matches.jsonl').open('x'))
        audit = stack.enter_context((folder/'farmers.jsonl').open('x'))
        groups, faults, mismatches = [], 0, 0
        for i, (seed, ld) in enumerate(high_deals(pure, offset, count)):
            matched = {k: MatchedSearch(w) for k,w in workers.items()}
            group = {}
            for team in TEAMS:
                table = TablePolicy(pure, farmers.get(team))
                rows = {'none': play(seed, -1, table, None, i)}
                for name in (reversed(matched) if i%2 else matched):
                    rows[name] = play(seed, ld, table, matched[name], i)
                anchor = rows['none']
                if any((r['landlord'], r['robs'], r['redeals']) != (ld, anchor['robs'], anchor['redeals'])
                       for r in rows.values()) or anchor['robs'] < 2:
                    raise RuntimeError('Mismatched auction')
                group[team] = rows
                for r in rows.values():
                    faults += sum(d['mode'].startswith('fallback') or d['ms'] >= 3000 or bool(d['discarded'])
                                  for d in r['decisions'])
            for seat in ((ld+1)%3, (ld+2)%3):
                check = play(seed, seat, pure, workers['candidate'], i)
                reference = group['champion']['none']
                mismatches += int(check['picks'] != reference['picks'] or check['reward'] != reference['reward'])
                faults += sum(d['mode'].startswith('fallback') or d['ms'] >= 3000 for d in check['decisions'])
                print(json.dumps(check), file=audit, flush=True)
            groups.append(group)
            print(json.dumps(group, allow_nan=False), file=log, flush=True)
            print(i+1, 'deals', flush=True)
        stats = summarize(groups, ARMS)
        report = dict(**entries, policy=meta, offset=offset, count=count, stats=stats,
                      profiles={k: asdict(v) for k,v in profiles.items()},
                      farmers={k:v.meta for k,v in farmers.items()}, faults=faults,
                      farmer_mismatches=mismatches, **gate(stats, mismatches, faults))
        commit(root, folder, report)
        print(folder, report['checks'], current(root))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=['challenge','status'])
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--candidate', type=Path, default=Path('runs/p4-8/joint01/candidate.pt'))
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.operation == 'status':
        print(current(args.root))
    else:
        challenge(args.root, args.candidate, args.count, args.device)


if __name__ == '__main__':
    main()
