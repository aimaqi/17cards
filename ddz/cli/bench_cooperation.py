"""Whole-deal ablations of a paired play scorer with identical auctions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.bench_farmers import ALL, SEATS
from ddz.cli.bench_landlord import paired_games, public_rows, summarize
from ddz.cli.cooperation_data import LANDLORD_ROTATION, ROTATION, RULE, SOURCE, external_mask
from ddz.cli.fit_cooperation import restore
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.eval.public import fixed_bid
from ddz.nn.cooperation import LANDLORD_GROUPS, proposals, ranked, rerank
from ddz.nn.farmers import GROUPS, stages
from ddz.nn.landlord import stages as landlord_stages
from ddz.obs.csr import segment_owner
from ddz.train.arena import DEV_BASE, actor_inputs, load_policy
from ddz.train.champion import atomic_json


def variants(mode, margin, landlord=False, levels=None):
    names = LANDLORD_GROUPS if landlord else GROUPS
    full = (1 << len(names)) - 1
    if mode == 'sweep':
        if levels is None:
            levels = (0., .1, .2, .35, .5) if landlord else (0., .05, .1, .2, .35)
        return {'base': (0, 0.), **{str(t): (full, t) for t in levels}}
    if landlord:
        masks = dict(base=0, landlord=full)
        if mode != 'both':
            masks.update({name: 1 << i for i, name in enumerate(names)})
    elif mode == 'roles':
        masks = SEATS
    elif mode == 'stages':
        masks = dict(base=0, both=ALL, **{name: 1 << i for i, name in enumerate(GROUPS)})
    else:
        masks = dict(base=0, both=ALL)
    return {key: (mask, margin) for key, mask in masks.items()}


@torch.inference_mode()
def propose(actor, net, b, device, team=None, *, thresholds=None):
    obs, legal = actor_inputs(actor, b, device)
    owner = segment_owner(legal.offsets, total_actions=len(legal.rec))
    h = actor.encode(obs)
    logits = actor._play(h, obs, legal, owner)
    idx, score, active = proposals(net, h, obs, legal, owner, logits)
    if team is not None:
        # Keep the verified farmers and bidding on both arms. A switch must
        # obey the same final closing mask as the deployed landlord.
        deployed = team.adjust(h, obs, legal, owner, logits)
        two = ranked(logits, owner, len(h), 2)
        switch = active
        if team.landlord_pair is not None:
            if thresholds is None:
                raise ValueError('Replacing a deployed landlord requires the candidate thresholds')
            # Rejecting a challenger restores the trunk choice, which can
            # itself differ from the incumbent's calibrated choice.
            switch = active & (score > torch.as_tensor(thresholds, device=device, dtype=score.dtype))
        changed = rerank(logits, idx, switch, tied=logits[two[:, 0]] == logits[two[:, 1]])
        if team.certified_close:
            from ddz.nn.plans import protect_closing
            changed = protect_closing(obs, legal, owner, changed, recapture=team.recapture,
                                      landlord_chain=team.landlord_chain)
        prior = ranked(deployed, owner, len(h), 1).flatten()
        other = ranked(changed, owner, len(h), 1).flatten()
        active &= prior != other
        idx = torch.stack((prior, torch.where(active, other, prior)), 1)
        if not torch.isfinite(deployed).all():
            raise ValueError('Non-finite team policy')
    if not torch.isfinite(score).all() or not torch.isfinite(logits).all():
        raise ValueError('Non-finite choice')
    return ((idx - legal.offsets[:-1, None]).int().cpu().numpy(),
            score.cpu().numpy(), active.cpu().numpy())


def play(pool, seeds, actor, net, device, arms, auction, lineup, external, counts, team=None):
    masks, levels = (np.asarray(x) for x in zip(*arms.values()))
    n = len(arms)

    def select(b):
        pub = b['public']
        phase = (landlord_stages if net.landlord else stages)(torch.from_numpy(pub)).numpy()
        arm_id = b['slot_ids'] % n
        replace = team is not None and team.landlord_pair is not None
        limits = levels[arm_id]
        idx, score, eligible = propose(actor, net, b, device, team, thresholds=limits if replace else None)
        external_seats = external_mask(pub, b['slot_ids']//n + (seeds[0] % 2), lineup)
        use = (eligible & ~external_seats & ((masks[arm_id] & (1 << phase)) != 0)
               & (replace | (score > limits)))
        picks = np.where(use, idx[:, 1], idx[:, 0])
        np.add.at(counts, (arm_id[use], phase[use]), 1)
        if auction == 'fixed':
            bid = pub[:, 3] == 0
            picks[bid] = fixed_bid(b)[bid]
        if external is not None:
            rows = np.flatnonzero(external_seats & pub[:, 3].astype(bool) & (np.diff(b['offsets']) > 1))
            if len(rows):
                picks[rows] = external.choose(public_rows(b, rows))
        return picks

    yield from paired_games(pool, seeds, arms, select)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, default=SOURCE)
    p.add_argument('--team', type=Path, help='Evaluate the landlord with a frozen calibrated farmer team')
    p.add_argument('--pair', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lineup', choices=sorted({name for name, _ in ROTATION+LANDLORD_ROTATION}), default='self')
    p.add_argument('--auction', choices=('native', 'fixed'), default='native')
    p.add_argument('--mode', choices=('sweep', 'roles', 'stages', 'both'), default='roles')
    p.add_argument('--margin', type=float, default=.1)
    p.add_argument('--levels', type=float, nargs='+', help='Run a specified set of thresholds in sweep mode')
    p.add_argument('--width', type=int, choices=range(2, 9), help='Evaluate a narrower candidate list')
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--count', type=int, default=8192)
    p.add_argument('--offset', type=int, required=True)
    p.add_argument('--resamples', type=int, default=2000)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args(argv)
    if args.levels and (args.mode != 'sweep' or not np.isfinite(args.levels).all()
                        or min(args.levels) < 0 or len(set(args.levels)) != len(args.levels)):
        p.error('Use distinct nonnegative finite thresholds in sweep mode')
    if (args.count < 2 or min(args.batch, args.resamples) < 1 or not np.isfinite(args.margin)
            or args.margin < 0 or args.offset < 0 or args.offset + args.count > 1 << 62):
        p.error('Invalid development range or match settings')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    actor, source = load_policy(args.policy, device)
    pair_hash = digest(args.pair)
    net, ck = restore(args.pair, source['sha256'], device)
    if ck['settings'].get('bomb_paths'):
        p.error('Use the packaged response specialist for full-game comparisons')
    team = team_meta = None
    if args.team:
        team, team_meta = load_policy(args.team, device)
        if (not net.landlord or team_meta['schema'] != 'ddz_team_v3' or team.cover != 'off'
                or team_meta['trained_rule'] != RULE or team.bomb_pair is not None or team.bomb_guard is not None
                or (team.landlord_pair is not None and net.regain_only)):
            p.error('Expected a compatible landlord scorer and a calibrated team')
        from ddz.cli.combine_team import verify_unchanged
        verify_unchanged(actor, team, ())
    if args.width is not None:
        if args.width > net.width:
            p.error('Cannot evaluate unseen candidate ranks')
        net.width = args.width
    lineups = LANDLORD_ROTATION if net.landlord else ROTATION
    if args.lineup not in {name for name, _ in lineups}:
        p.error('The external policy would replace the player under test')
    groups = LANDLORD_GROUPS if net.landlord else GROUPS
    sign = 1 if net.landlord else -1
    external = None if args.lineup == 'self' else DouZero('douzero-'+args.lineup.split('-')[-1], device)
    arms = variants(args.mode, args.margin, net.landlord, args.levels)
    if net.regain_only:
        if args.mode == 'sweep':
            arms = {name: (mask & 2, limit) for name, (mask, limit) in arms.items()}
        else:
            arms = dict(base=(0, args.margin), regain=(2, args.margin))
    pool = _ddz_cpp.EnvPool(8, (len(arms)*args.batch+7)//8, False)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/'tables.jsonl'
    scores = []
    counts = np.zeros((len(arms), len(groups)), np.int64)
    with path.open('x') as f:
        for lo in range(0, args.count, args.batch):
            start = DEV_BASE + args.offset + lo
            seeds = range(start, start+min(args.batch, args.count-lo))
            games = play(pool, seeds, actor, net, device, arms, args.auction, args.lineup, external, counts, team)
            for tables in games:
                scores.append([sign*r['reward'][r['landlord']]/2 for r in tables.values()])
                print(json.dumps(tables, separators=(',', ':')), file=f)
            if lo % (4*args.batch) == 0:
                print(len(scores), '/', args.count, flush=True)
    if (pair_hash != digest(args.pair) or digest(args.policy) != source['sha256']
            or (args.team and team_meta['sha256'] != digest(args.team))):
        raise ValueError('Changed policy during match')
    report = dict(base=source, team=team_meta, pair=pair_hash, width=net.width, lineup=args.lineup, auction=args.auction, rule=RULE,
                  external=None if external is None else external.meta, arms=arms, groups=groups,
                  changes=dict(zip(arms, counts.tolist())), device=args.device, precision='fp32',
                  batch=args.batch, count=args.count, offset=args.offset, tables=len(arms)*args.count,
                  score='landlord_half' if net.landlord else 'farmer_team_per_seat',
                  results=summarize(scores, arms, args.resamples),
                  tables_sha256=digest(path))
    atomic_json(args.out/'summary.json', report)
    for name, row in report['results'].items():
        delta = row['score_change']
        print(name, 'score', round(delta['mean_diff'], 5), [round(x, 5) for x in delta['ci95']],
              'win pp', round(row['win_pp_change']['mean_diff'], 3), 'changes', counts[list(arms).index(name)].sum())


if __name__ == '__main__':
    main()
