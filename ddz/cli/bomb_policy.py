"""Attach a verified response specialist to the team used for its continuations."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from ddz import _ddz_search_cpp
from ddz.cli.combine_team import verify_unchanged
from ddz.cli.cooperation_data import SOURCE
from ddz.cli.fit_cooperation import restore
from ddz.eval.assets import digest
from ddz.nn.bombs import GROUPS, specialist
from ddz.train.arena import load_policy
from ddz.train.champion import POLICY, RULE, atomic_json
from ddz.train.checkpoint import save_policy_only


def attach(team, net, margins, *, multiple=False, guard=None, order_only=False):
    if (team.schema != 'ddz_team_v3' or team.cover != 'off' or not team.landlord_chain
            or team.landlord_pair is None or team.landlord_pair.width != 2
            or team.bomb_pair is not None or team.bomb_guard is not None):
        raise ValueError('Expected an unmodified landlord chain team')
    actor = copy.deepcopy(team)
    if net is not None:
        limits = torch.as_tensor(margins, dtype=torch.float32)
        if limits.shape != (len(GROUPS),) or not ((limits >= 0) & torch.isfinite(limits)).all():
            raise ValueError('Invalid bomb margins')
        actor.bomb_pair = specialist(actor.cfg.trunk_dim)
        actor.bomb_pair.load_state_dict(net.state_dict(), strict=True)
        actor.multiple_bombs = multiple or order_only
        actor.bomb_order_only = order_only
        actor.register_buffer('bomb_margin', limits.clone())
    elif guard is None or multiple or order_only or margins is not None:
        raise ValueError('Guard-only models cannot use bomb order settings')
    if guard is not None:
        actor.bomb_guard = copy.deepcopy(guard)
    verify_unchanged(team, actor, ())
    return actor.requires_grad_(False).eval()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--team', type=Path, required=True)
    p.add_argument('--pair', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--margins', type=float, nargs=3, metavar=GROUPS)
    p.add_argument('--multiple', action='store_true', help='Only revisit a bomb when another is playable')
    p.add_argument('--order-only', action='store_true', help='Only allow the new scorer to swap one bomb for another')
    p.add_argument('--guard', type=Path, help='Second opinion on an escalation from pass to bomb')
    args = p.parse_args(argv)
    if bool(args.pair) != bool(args.margins) or not (args.pair or args.guard):
        p.error('Use --guard and/or --pair with --margins')
    torch.set_num_threads(1)
    cpu = torch.device('cpu')
    team, meta = load_policy(args.team, cpu)
    base, source = load_policy(SOURCE, cpu)
    verify_unchanged(base, team, ())
    net = key = epoch = None
    if args.pair:
        log = json.loads((args.pair.parent/'metrics.json').read_text())
        key = digest(args.pair)
        net, ck = restore(args.pair, source['sha256'], cpu)
        cfg = ck['settings']
        epoch = ck['epoch']
        if (meta['trained_rule'] != RULE or not cfg.get('bomb_paths') or not cfg.get('rank_paths')
                or cfg.get('continuation') != meta['sha256'] or cfg != log['settings']
                or cfg['closing_sha256'] != digest(Path(_ddz_search_cpp.__file__))
                or key != log['sha256'] or key != digest(args.pair) or log['selected'] != epoch):
            raise ValueError('Response model does not match the trained team and closing engine')
    guard = guard_key = None
    if args.guard:
        guard_key = digest(args.guard)
        guard, parent = restore(args.guard, source['sha256'], cpu)
        evidence = json.loads((args.guard.parent/'metrics.json').read_text())
        if (guard_key != digest(args.guard) or guard_key != evidence['sha256']
                or parent['settings'] != evidence['settings'] or parent['epoch'] != evidence['selected']
                or not guard.landlord or guard.width != 2 or guard.pressure is None
                or parent['settings'].get('bomb_paths') or guard.regain_only):
            raise ValueError('Expected a verified two-choice pressure model')
    actor = attach(team, net, args.margins, multiple=args.multiple, guard=guard, order_only=args.order_only)
    args.out.mkdir(parents=True, exist_ok=False)
    save_policy_only(args.out/POLICY, actor, RULE, meta['generation'], meta['total_rows'])
    deployed, saved = load_policy(args.out/POLICY, cpu)
    verify_unchanged(actor, deployed, ())
    atomic_json(args.out/'components.json', dict(source=meta, policy=saved, pair=key, guard=guard_key,
                multiple=actor.multiple_bombs, order_only=actor.bomb_order_only,
                margins=dict(zip(GROUPS, args.margins or ())), epoch=epoch, path=str(args.pair) if key else None,
                guard_path=str(args.guard) if guard_key else None))
    print(args.out/POLICY, saved['sha256'])


if __name__ == '__main__':
    main()
