"""P5-2. Compare two decisions on the same deal with matched continuations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from filelock import FileLock

from ddz import _ddz_cpp
from ddz.cli.bench_landlord import public_rows
from ddz.cli.landlord_data import best
from ddz.cli.response_data import results
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.eval.public import fixed_bid
from ddz.nn.cooperation import LANDLORD_GROUPS
from ddz.nn.evidence import recent_plays
from ddz.nn.farmers import GROUPS, last_two, stages
from ddz.nn.landlord import stages as landlord_stages
from ddz.train.arena import actor_inputs, greedy, load_policy
from ddz.train.champion import RULE, atomic_json
from ddz.train.checkpoint import _atomic_torch_save
from ddz.train.league import deal_seed

SOURCE = Path('runs/p5-2/p5-139533/policy_latest.pt')
SCHEMA = 'ddz_cooperation_data_v1'
# Each block uses a single frozen opponent. Partner replaces just one farmer.
ROTATION = (('self', 'native'), ('douzero-adp', 'native'), ('self', 'fixed'),
            ('douzero-wp', 'fixed'), ('self', 'native'), ('partner-adp', 'fixed'),
            ('douzero-adp', 'fixed'), ('self', 'native'), ('partner-wp', 'native'),
            ('douzero-wp', 'native'), ('self', 'fixed'), ('self', 'native'))
LANDLORD_ROTATION = tuple((name.replace('douzero-', 'farmers-'), auction)
                          for name, auction in ROTATION)


def training_seed(index, landlord=False):
    if not 0 <= index < 1 << 48:
        raise ValueError('Invalid cooperation deal index')
    return deal_seed(4242, (1 << (60 if landlord else 58)) + index)


def external_mask(pub, deals, lineup):
    if lineup == 'self':
        return np.zeros(len(pub), bool)
    if lineup.startswith('partner-'):
        # Replace down on even deals, up on odd ones. Preserve this choice on forks.
        return pub[np.arange(len(pub)), 17 - (deals % 2)].astype(bool)
    if lineup.startswith('farmers-'):
        return pub[:, 15] == 0
    return pub[:, 15].astype(bool)


def action_blocks(offsets, rows, limit=24000, max_rows=3072):
    """Bound inference by both the number of legal moves and table histories."""
    ends = np.diff(offsets)[rows].astype(np.int64).cumsum()
    lo = 0
    while lo < len(rows):
        cap = (ends[lo-1] if lo else 0) + limit
        stop = min(lo+max_rows, max(lo+1, int(ends.searchsorted(cap, side='right'))))
        yield rows[lo:stop]
        lo = stop


def play(pool, seeds, deal_ids, actor, device, opponent, lineup, auction, prefixes=None,
         *, compact=False):
    specs = [_ddz_cpp.EpisodeSpec(i, seed, RULE, [0]*3) for i, seed in enumerate(seeds)]
    if prefixes is None:
        pool.reset_generation(specs)
    else:
        pool.reset_prefixes(specs, prefixes)
    while not pool.is_done():
        b, = pool.gather_batches(True, 16)
        play_rows = b['public'][:, 3].astype(bool)
        optional = np.diff(b['offsets']) > 1
        external = (external_mask(b['public'], deal_ids[b['slot_ids']], lineup) & play_rows & optional
                    if opponent is not None else np.zeros(len(play_rows), bool))
        if compact:
            # A forced pass, a scripted bid and an external move do not
            # require an inference by the continuation team.
            learned = optional & ~external
            if auction == 'fixed':
                picks = fixed_bid(b)
                learned &= play_rows
            else:
                picks = np.zeros(len(learned), np.int32)
            for rows in action_blocks(b['offsets'], np.flatnonzero(learned)):
                picks[rows] = greedy(actor, public_rows(b, rows), device, False, False)
        else:
            picks = greedy(actor, b, device, False, auction == 'fixed')
        if opponent is not None:
            rows = np.flatnonzero(external)
            if compact:
                for part in action_blocks(b['offsets'], rows):
                    picks[part] = opponent.choose(public_rows(b, part))
            elif len(rows):
                picks[rows] = opponent.choose(public_rows(b, rows))
        pool.step_batches(b['slot_ids'], b['seats'], picks, np.zeros(len(picks), np.float32))
    return results(pool, seeds)


def eligible(pub, off, rec, deals, lineup, landlord=False):
    # Preserve all already available finishes, including optional bomb-before-finish plays.
    return ((pub[:, 3] == 1) & (pub[:, 15] == int(landlord)) & (np.diff(off) >= 2)
            & ~external_mask(pub, deals, lineup)
            & (np.maximum.reduceat(rec[:, 18], off[:-1]) < pub[:, 23]))


def select(pub, off, rec, deals, lineup, rng, per_deal, landlord=False, *, available=None,
           pressure=False):
    """Only information available at the decision can affect sampling priority."""
    ok = eligible(pub, off, rec, deals, lineup, landlord)
    if available is not None:
        ok &= available
    rows = np.flatnonzero(ok)
    if not len(rows):
        raise RuntimeError('No discretionary moves')
    # Weighted sampling without replacement. Keep ordinary plays for calibration.
    p = pub[rows]
    bomb = np.maximum.reduceat(rec[:, 15], off[:-1])[rows] >= 13
    weight = (1. + .7 * (p[:, 22] == 1) + .5 * (p[:, 24:26].min(1) <= 3)
              + .6 * (p[:, 35:38].sum(1) >= 2) + 1.0 * bomb)
    race = rng.exponential(size=len(rows)) / weight
    if landlord:
        # Include the opening on every deal with a nontrivial landlord lead.
        race[p[:, 26] == 0] = -1.
    if pressure:
        # Sample decisions with the actual stake, including personal doubles.
        # Keep ordinary replies as controls. Never sample by the eventual payout.
        stake = (1+p[:, 41].astype(int)) * (2+p[:, 44]+p[:, 47])
        high = (stake << p[:, 35:38].sum(1, dtype=np.int64)) >= 8
        race = rng.exponential(size=len(rows))/(1 + 3*high + 3*bomb + 2*(p[:, 22] == 1))
    order = np.lexsort((race, deals[rows]))
    sorted_ids = deals[rows[order]]
    i = np.arange(len(rows))
    rank = i - np.maximum.accumulate(np.where(np.r_[True, np.diff(sorted_ids) != 0], i, 0))
    return np.sort(rows[order[rank < per_deal]])


@torch.inference_mode()
def encode(actor, b, rows, device):
    """Compute only from the root seat's observation. Keep all legal moves for distillation."""
    seen = public_rows(b, rows)
    off = seen['offsets']
    obs, legal = actor_inputs(actor, seen, device)
    h = actor.encode(obs)
    base = actor._logits_from_h(h, obs.cards, legal)
    logits = actor._play(h, obs, legal, None).float().cpu().numpy()
    prior = best(logits, off[:-1])
    flat = prior + off[:-1]
    other = logits.copy()
    other[flat] = -np.inf
    alt = best(other, off[:-1])
    if not np.isfinite(logits).all() or (prior == alt).any():
        raise RuntimeError('Invalid action pair')
    return dict(cards=seen['cards'], public=seen['public'], h=h.half().cpu().numpy(),
                recent=last_two(obs).cpu().numpy(), lengths=np.diff(off).astype(np.int32),
                rec=seen['legal_rec'], base=base.float().cpu().numpy(), logits=logits,
                moves=np.stack((prior, alt), 1))


def encode_chunks(actor, b, rows, device, limit=24000):
    """Bound peak memory by legal-action count. Keep every row indivisible."""
    parts = [encode(actor, b, part, device) for part in action_blocks(b['offsets'], rows, limit)]
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def packed(traces):
    buf = np.full((len(traces), max(map(len, traces))), -1, dtype=np.int32)
    for i, picks in enumerate(traces):
        buf[i, :len(picks)] = picks
    return buf


def sample_alternative(data, width, rng, rank=None, *, bomb_paths=False):
    """Draw a challenger uniformly from legal ranks 2..width, with stable legal-order ties."""
    lengths = data['lengths']
    if rank is None:
        rank = rng.integers(2, np.minimum(lengths, width)+1, dtype=np.int32)
    starts = lengths.cumsum()-lengths
    scores = data['logits'].copy()
    if bomb_paths:
        scores[~bomb_options(data['rec'])] = -np.inf
    scores[starts+data['moves'][:, 0]] = -np.inf
    for i in range(2, width+1):
        alt = best(scores, starts)
        choose = rank == i
        data['moves'][choose, 1] = alt[choose]
        scores[starts+alt] = -np.inf
    data['choice_rank'] = rank.astype(np.uint8)


def bomb_options(rec):
    """Pass and all legal bombs, including the rocket. PLAY rows only."""
    return np.isin(rec[:, 15], (0, 13, 14))


def all_alternatives(data, rows, width, *, bomb_paths=False):
    """Encode once per root, then pair the same best move with every feasible challenger."""
    lengths = data['lengths']
    if bomb_paths:
        starts = lengths.cumsum()-lengths
        valid = bomb_options(data['rec'])
        count = np.add.reduceat(valid, starts)-1
        if (not valid[starts+data['moves'][:, 0]].all() or (count < 1).any()
                or (count >= width).any()):
            raise ValueError('Incomplete bomb response set')
    else:
        count = np.minimum(lengths, width) - 1
    root = np.repeat(np.arange(len(rows)), count)
    rank = 2 + np.arange(len(root)) - (count.cumsum()-count)[root]
    old = (lengths.cumsum()-lengths)[root]
    sizes = lengths[root]
    new = sizes.cumsum()-sizes
    actions = np.arange(sizes.sum()) + np.repeat(old-new, sizes)
    for k, value in data.items():
        data[k] = value[actions if k in ('rec', 'base', 'logits') else root]
    sample_alternative(data, width, None, rank, bomb_paths=bomb_paths)
    return rows[root]


def discretionary_regains(b, teacher, *, include_replies=False):
    """Exclude openings and positions already solved by the frozen closer."""
    pub = b['public']
    mask = ((pub[:, 3] == 1) & (pub[:, 15] == 1) & ((pub[:, 22] == 1) | include_replies)
            & (pub[:, 26] > 0) & (np.diff(b['offsets']) > 1))
    if getattr(teacher, 'certified_close', False) and mask.any():
        from ddz.nn.closing import closing_moves
        rows = np.flatnonzero(mask)
        part = public_rows(b, rows)
        wins = closing_moves(part['cards'], part['public'], part['legal_rec'], part['offsets'],
                             recapture=teacher.recapture, landlord_chain=teacher.landlord_chain)
        mask[rows] &= np.maximum.reduceat(wins, part['offsets'][:-1]) == 0
    return mask


def collect(pool, actor, device, opponent, lineup, auction, start, size, per_deal, landlord=False,
            *, width=2, continuation=None, compact=False, fork_batch=None, regain_paths=False,
            pressure=False, bomb_paths=False):
    ids = np.arange(start, start+size)
    seeds = [training_seed(i, landlord) for i in range(start, start+size)]
    teacher = actor if continuation is None else continuation
    source = play(pool, seeds, ids, teacher, device, opponent, lineup, auction, compact=compact)
    b = pool.build_train_batch(True, 16, True)
    slots = b['episode_ids']
    available = (discretionary_regains(b, teacher, include_replies=pressure or bomb_paths)
                 if regain_paths or pressure or bomb_paths else None)
    if bomb_paths:
        # Anchor on the actual incumbent decision. Exclude ordinary covers,
        # certified finishes and the region handled by the endgame solver.
        pub, rec, starts = b['public'], b['legal_rec'], b['offsets'][:-1]
        available &= ((pub[:, 22] == 0) & ((pub[:, 23] > 10) | (pub[:, 24:26].sum(1) > 16))
                      & (np.maximum.reduceat(rec[:, 15], starts) >= 13)
                      & bomb_options(rec[starts+b['picks']]))
    rows = select(b['public'], b['offsets'], b['legal_rec'], ids[slots], lineup,
                  np.random.default_rng([52, start]), per_deal, landlord, available=available,
                  pressure=pressure)
    data = (encode_chunks if compact else encode)(teacher if bomb_paths else actor, b, rows, device)
    if compact:
        data['events'] = recent_plays(torch.from_numpy(b['hist'][rows]),
                                      torch.from_numpy(b['mask'][rows])).numpy()
    paths = regain_paths or bomb_paths
    if paths:
        if bomb_paths and not np.array_equal(data['moves'][:, 0], b['picks'][rows]):
            raise ValueError('Re-encoded bomb responses differ from the reference game')
        rows = all_alternatives(data, rows, width, bomb_paths=bomb_paths)
    elif width > 2:
        sample_alternative(data, width, np.random.default_rng([53, start]))
    # The C++ log emits all seats contiguously per episode, simultaneous doubles included.
    start_row = np.maximum.accumulate(np.where(np.r_[True, np.diff(slots) != 0], np.arange(len(slots)), 0))
    pos = rows - start_row[rows]
    slots = slots[rows]
    # Reuse an actual continuation only when the recorded intervention agrees.
    # If a stronger teacher chose neither of the two moves, replay both.
    prior = [source[s]['picks'] for s in slots]
    original = [source[s] for s in slots]
    alternative = original.copy()
    forks = [(int(i), j) for j in (1, 0)
             for i in np.flatnonzero(b['picks'][rows] != data['moves'][:, j])
             if j or not paths or data['choice_rank'][i] == 2]
    block_size = size if fork_batch is None else fork_batch
    for lo in range(0, len(forks), block_size):
        block = forks[lo:lo+block_size]
        pick = [prior[i][:pos[i]] + [int(data['moves'][i,j])] for i,j in block]
        index = slots[[i for i,_ in block]]
        branches = play(pool, [seeds[s] for s in index], ids[index], teacher, device, opponent,
                        lineup, auction, pick, compact=compact)
        for (i,j), branch, prefix in zip(block, branches, pick, strict=True):
            if branch['picks'][:len(prefix)] != prefix or branch['landlord'] != source[slots[i]]['landlord']:
                raise RuntimeError('Replay diverged before the intervention')
            (alternative if j else original)[i] = branch
    if paths:
        # Every challenger at this position shares exactly one anchor trace.
        original = [original[i-int(rank)+2] for i, rank in enumerate(data['choice_rank'])]
    pairs = list(zip(original, alternative, strict=True))
    rewards = np.asarray([[r['reward'] for r in pair] for pair in pairs], np.int64)
    seats = b['seats'][rows].astype(np.int64)
    ll = np.asarray([r['landlord'] for r in original])
    if ((ll == seats) != landlord).any():
        raise RuntimeError('Incorrect role in training set')
    # Private information is an auxiliary training target only.
    if landlord:
        data['down_target'] = b['private'][rows, 0]
    else:
        data['landlord_target'] = b['private'][rows, (ll - seats) % 3 - 1]
    data.update(deal=ids[slots], pos=pos.astype(np.int32), seat=seats, rewards=rewards,
                traces=packed([r['picks'] for pair in pairs for r in pair]).reshape(len(rows), 2, -1))
    if compact and data['traces'].max() <= np.iinfo(np.int16).max:
        data['traces'] = data['traces'].astype(np.int16)
    return {k:torch.from_numpy(v) for k,v in data.items()}


def combine(parts):
    longest = max(x['traces'].shape[2] for x in parts)
    for x in parts:
        x['traces'] = torch.nn.functional.pad(x['traces'], (0, longest-x['traces'].shape[2]), value=-1)
    return {k:torch.cat([x[k] for x in parts]) for k in parts[0]}


def generate(args):
    device = torch.device(args.device)
    actor, meta = load_policy(args.policy, device)
    if (meta['schema'] != 'ddz_team_v1' or meta['trained_rule'] != RULE or actor.cover != 'off'
            or not actor.cfg.uses_gru):
        raise ValueError('Expected a full-history P5 team without overrides')
    opponents = {k: DouZero('douzero-'+k, device) for k in ('adp','wp')} if not args.self_only else {}
    groups = LANDLORD_GROUPS if args.landlord else GROUPS
    phase = landlord_stages if args.landlord else stages
    lineup = LANDLORD_ROTATION if args.landlord else ROTATION
    if args.self_only:
        lineup = (('self', 'native'),)
    settings = dict(schema=SCHEMA, source=meta['sha256'], offset=args.offset,
                    batch=args.batch, blocks=args.blocks, per_deal=args.per_deal,
                    lineup=[list(r) for r in lineup], engine=digest(Path(_ddz_cpp.__file__)),
                    opponents={k:v.meta for k,v in opponents.items()})
    if args.landlord:
        settings['landlord'] = True
    if args.width > 2:
        settings['width'] = args.width
    if args.regain_paths:
        settings['regain_paths'] = True
    if args.bomb_paths:
        from ddz import _ddz_search_cpp
        settings.update(bomb_paths=True, closing_sha256=digest(Path(_ddz_search_cpp.__file__)))
    if args.pressure:
        settings['pressure'] = True
    if args.compact:
        settings['compact'] = True
    if args.fork_batch is not None:
        settings['fork_batch'] = args.fork_batch
    continuation = None
    if args.continuation:
        continuation, source = load_policy(args.continuation, device)
        if (source['schema'] != 'ddz_team_v3' or source['trained_rule'] != RULE
                or continuation.cover != 'off'):
            raise ValueError('Expected a calibrated team for continuations')
        target = continuation.state_dict()
        if any(not torch.equal(v, target[k]) for k, v in actor.state_dict().items()):
            raise ValueError('Continuation changed the frozen P5 policy')
        settings['continuation'] = source['sha256']
    path = args.out/'manifest.json'
    info = dict(settings=settings, policy=meta, shards=[])
    if args.resume:
        previous = json.loads(path.read_text())
        if previous['settings'] != json.loads(json.dumps(settings)) or len(previous['shards']) > args.shards:
            raise ValueError('Dataset source or settings changed')
        for i, item in enumerate(previous['shards']):
            if item['file'] != f'{i:05d}.pt' or item['sha256'] != digest(args.out/item['file']):
                raise ValueError('Invalid training shard')
        info = previous
    else:
        atomic_json(path, info)
    slots = max(args.batch, args.fork_batch or 0)
    pool = _ddz_cpp.EnvPool(10, (slots+9)//10, False)
    for i in range(len(info['shards']), args.shards):
        t = time.monotonic()
        start = args.offset+i*args.blocks*args.batch
        name, auction = lineup[i % len(lineup)]
        opponent = None if name == 'self' else opponents[name.split('-')[-1]]
        parts = [collect(pool, actor, device, opponent, name, auction, start+j*args.batch,
                         args.batch, args.per_deal, args.landlord, width=args.width,
                         continuation=continuation, compact=args.compact,
                         fork_batch=args.fork_batch, regain_paths=args.regain_paths,
                         pressure=args.pressure, bomb_paths=args.bomb_paths) for j in range(args.blocks)]
        data = combine(parts)
        del parts
        if not all(torch.isfinite(data[k]).all() for k in ('base','logits','h')):
            raise FloatingPointError('Non-finite root')
        dest = args.out/f'{i:05d}.pt'
        _atomic_torch_save(data,dest)
        changed = (data['rewards'][:,0] != data['rewards'][:,1]).any(1)
        row = dict(file=dest.name, lineup=name, auction=auction, start=start, deals=args.blocks*args.batch,
                   rows=len(data['h']), changed=int(changed.sum()),
                   decisions=dict(zip(groups, torch.bincount(phase(data['public']), minlength=len(groups)).tolist())),
                   sha256=digest(dest), seconds=time.monotonic()-t)
        if args.width > 2:
            row['ranks'] = torch.bincount(data['choice_rank'].long(), minlength=args.width+1)[2:].tolist()
        if args.regain_paths or args.bomb_paths:
            row['roots'] = row['ranks'][0]
        info['shards'].append(row)
        atomic_json(path, info)
        print(i+1, name, auction, row['rows'], 'pairs', row['changed'], 'different payouts',
              round(row['seconds'],2), 's', flush=True)
        del data


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',type=Path,default=SOURCE)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--blocks',type=int,default=4)
    p.add_argument('--per-deal',type=int,default=5)
    p.add_argument('--shards',type=int,default=12)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--self-only',action='store_true')
    p.add_argument('--landlord', action='store_true')
    p.add_argument('--continuation', type=Path, help='Frozen calibrated team for both complete continuations')
    p.add_argument('--width', type=int, default=2, choices=range(2, 9))
    p.add_argument('--compact', action='store_true', help='Bound action batches and skip forced inference')
    p.add_argument('--fork-batch', type=int, help='Group more independent continuation tables in a single pool')
    p.add_argument('--regain-paths', action='store_true', help='Compare the top moves at the same landlord re-lead')
    p.add_argument('--bomb-paths', action='store_true',
                   help='Compare passing with every legal bomb at unsolved landlord responses')
    p.add_argument('--pressure', action='store_true', help='Sample landlord replies and re-leads with extra high stakes and bombs')
    args=p.parse_args(argv)
    if args.bomb_paths and not (args.landlord and args.continuation and args.compact
                                and args.width == 6 and not args.regain_paths and not args.pressure):
        p.error('--bomb-paths requires --landlord --compact --width 6 and a continuation team')
    if args.regain_paths and not (args.landlord and args.width >= 3 and args.compact):
        p.error('--regain-paths requires --landlord --width >= 3 --compact')
    if args.pressure and not (args.landlord and args.compact and args.width == 2 and args.continuation):
        p.error('--pressure requires --landlord --compact --width 2 and a continuation team')
    if args.fork_batch is not None and (args.fork_batch < 1 or not args.compact):
        p.error('--fork-batch needs --compact and a positive table count')
    if (min(args.batch,args.blocks,args.shards,args.per_deal)<1 or args.offset<0
            or args.offset+args.shards*args.blocks*args.batch > 1<<48):
        p.error('Invalid training range')
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=args.resume)
    with FileLock(args.out/'.lock',timeout=0):
        generate(args)


if __name__ == '__main__':
    main()
