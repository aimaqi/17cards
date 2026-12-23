"""Package independently tested play and auction improvements on an immutable team."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from ddz.cli.cooperation_data import SOURCE
from ddz.cli.fit_auction import restore
from ddz.cli.fit_cooperation import restore as restore_pair
from ddz.eval.assets import digest
from ddz.nn.auction import GROUPS
from ddz.nn.calibrated import CalibratedTeam
from ddz.nn.cooperation import LANDLORD_GROUPS
from ddz.nn.farmers import SCHEMA, GROUPS as FARMER_GROUPS
from ddz.train.arena import load_policy
from ddz.train.champion import RULE, POLICY, atomic_json
from ddz.train.checkpoint import save_policy_only


def verify_unchanged(base, candidate, exclusions):
    target = candidate.state_dict()
    for name, t in base.state_dict().items():
        if not name.startswith(exclusions) and (name not in target or not torch.equal(t, target[name])):
            raise ValueError(f'Changed protected parameter {name}')


def compose(base, bid=None, mix=None, farmers=None, weight=1., *, pair=None, margins=None,
            landlord_pair=None, landlord_margins=None, certified_close=False, recapture=False,
            landlord_chain=0):
    """Use only the selected modules. Leave the original policy object untouched."""
    if base.schema != SCHEMA or base.cover != 'off' or not 0 <= weight <= 1:
        raise ValueError('Expected an unmodified P5 team and valid farmer weight')
    if recapture and not certified_close:
        raise ValueError('Recapture needs certified closing')
    if not isinstance(landlord_chain, int) or landlord_chain not in (0, 1, 2, 3, 4, 5, 6):
        raise ValueError('Invalid landlord chain mode')
    if landlord_chain and not recapture:
        raise ValueError('Landlord chain needs recapture')
    actor = copy.deepcopy(base).requires_grad_(False)
    if farmers is not None:
        if farmers.schema != SCHEMA or farmers.cover != 'off':
            raise ValueError('Invalid farmer policy')
        verify_unchanged(base, farmers, ('farmer_head.',))
        if weight == 1.:
            actor.farmer_head.load_state_dict(farmers.farmer_head.state_dict())
        else:
            for out, inc in zip(actor.farmer_head.parameters(), farmers.farmer_head.parameters(), strict=True):
                out.lerp_(inc, weight)
    if bid is not None or pair is not None or landlord_pair is not None or certified_close:
        combined = CalibratedTeam(actor, plans=None if bid is None else bid.plans,
                                  pair_plans=None if pair is None else pair.plans,
                                  landlord_plans=None if landlord_pair is None else landlord_pair.plans)
        combined.farmer_head = actor.farmer_head
        combined.farmer_mix.copy_(actor.farmer_mix)
        combined.certified_close = certified_close
        combined.recapture = recapture
        combined.landlord_chain = landlord_chain
        actor = combined
    if bid is not None:
        actor.auction = copy.deepcopy(bid)
        mix = torch.as_tensor(mix, dtype=torch.float32)
        if mix.shape != (len(GROUPS),) or not ((mix >= 0) & (mix <= 1)).all():
            raise ValueError('Expected one mixing weight between 0 and 1 per auction stage')
        actor.bid_mix.copy_(mix)
    for net, limits, groups, prefix in ((pair, margins, FARMER_GROUPS, ''),
                                        (landlord_pair, landlord_margins, LANDLORD_GROUPS, 'landlord_')):
        if net is None:
            continue
        if net.landlord != bool(prefix):
            raise ValueError('Wrong role for play model')
        if limits is None:
            raise ValueError('Missing play margins')
        values = torch.as_tensor(limits, dtype=torch.float32)
        if values.shape != (len(groups),) or not ((values >= 0) & torch.isfinite(values)).all():
            raise ValueError('Expected one nonnegative margin per decision type')
        setattr(actor, prefix+'pair', copy.deepcopy(net))
        getattr(actor, prefix+'margin').copy_(values)
    verify_unchanged(base, actor, ('farmer_head.',) if farmers is not None else ())
    return actor.requires_grad_(False).eval()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, default=SOURCE)
    p.add_argument('--out', type=Path, required=True)
    farmer = p.add_mutually_exclusive_group()
    farmer.add_argument('--farmers', type=Path)
    farmer.add_argument('--pair', type=Path)
    p.add_argument('--margins', type=float, nargs='+', default=[.2])
    p.add_argument('--landlord-pair', type=Path)
    p.add_argument('--landlord-margins', type=float, nargs='+', default=[.2])
    p.add_argument('--pair-width', type=int, choices=range(2, 9))
    p.add_argument('--landlord-width', type=int, choices=range(2, 9))
    p.add_argument('--certified-close', action='store_true')
    p.add_argument('--recapture', action='store_true', help='Also certify one contested trick before the forced finish')
    p.add_argument('--landlord-chain', nargs='?', type=int, choices=(1, 2, 3, 4, 5, 6), default=0, const=2,
                   help='Repeated landlord leads (1), counterbombs (2), reserve rocket (3), verify the next lead (4), safe delay (5), preserve early opportunities (6)')
    p.add_argument('--weight', type=float, default=1.)
    p.add_argument('--bid', type=Path)
    p.add_argument('--bid-mix', type=float, nargs=len(GROUPS), default=[1.]*len(GROUPS), metavar=GROUPS)
    args = p.parse_args(argv)
    if not (args.farmers or args.bid or args.pair or args.landlord_pair or args.certified_close):
        p.error('Provide at least one trained component')
    torch.set_num_threads(1)
    device = torch.device('cpu')
    base, meta = load_policy(args.policy, device)
    if meta['trained_rule'] != RULE or meta['schema'] != SCHEMA:
        p.error('Expected P5 team source')
    info = dict(source=meta, certified_close=args.certified_close, recapture=args.recapture,
                landlord_chain=args.landlord_chain)
    farmers = bid = None
    if args.farmers:
        farmers, fm = load_policy(args.farmers, device)
        if fm['trained_rule'] != RULE:
            p.error('Wrong farmer ruleset')
        info['farmers'] = dict(policy=fm, weight=args.weight)
    if args.bid:
        sha = digest(args.bid)
        bid, ck = restore(args.bid, meta['sha256'], device)
        if sha != digest(args.bid):
            raise ValueError('Auction weights changed during export')
        info['bid'] = dict(path=str(args.bid), sha256=sha, rows=ck['rows'], epoch=ck['epoch'],
                           strength=bid.strength is not None,
                           mix=dict(zip(GROUPS, args.bid_mix)))
    pairs = {}
    for name, path, limits, groups in (('pair', args.pair, args.margins, FARMER_GROUPS),
                                        ('landlord_pair', args.landlord_pair, args.landlord_margins, LANDLORD_GROUPS)):
        if path is None:
            continue
        sha = digest(path)
        net, ck = restore_pair(path, meta['sha256'], device)
        if ck['settings'].get('bomb_paths'):
            p.error('Attach a response specialist with ddz.cli.bomb_policy')
        if sha != digest(path):
            raise ValueError('Play weights changed during export')
        width = args.pair_width if name == 'pair' else args.landlord_width
        if width is not None:
            if width > net.width:
                p.error('Cannot deploy unseen candidate ranks')
            net.width = width
        if len(limits) == 1:
            limits *= len(groups)
        pairs[name] = net
        info[name] = dict(path=str(path), sha256=sha, rows=ck['rows'], epoch=ck['epoch'],
                          width=net.width, conditional=net.conditional, evidence=net.responses is not None,
                          control=net.control is not None, pressure=net.pressure is not None,
                          regain_only=net.regain_only,
                          margins=dict(zip(groups, limits)))
    team = compose(base, bid, args.bid_mix, farmers, args.weight, **pairs,
                   margins=args.margins, landlord_margins=args.landlord_margins,
                   certified_close=args.certified_close, recapture=args.recapture, landlord_chain=args.landlord_chain)
    args.out.mkdir(parents=True, exist_ok=False)
    save_policy_only(args.out/POLICY, team, RULE, meta['generation'], meta['total_rows'])
    deployed, saved = load_policy(args.out/POLICY, device)
    verify_unchanged(team, deployed, ())
    info['policy'] = saved
    atomic_json(args.out/'components.json', info)
    print(args.out/POLICY, saved['sha256'])


if __name__ == '__main__':
    main()
