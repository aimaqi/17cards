"""Compare playing the rocket first with a quad on matched landlord continuations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.audit_cooperation import verify_paths
from ddz.cli.bench_search import replay
from ddz.cli.cooperation_data import training_seed
from ddz.cli.fit_cooperation import counter_bombs, split
from ddz.cli.inspect_pairs import first_swaps
from ddz.env.types import ActionKind
from ddz.train.arena import statistics
from ddz.train.champion import atomic_json
from ddz.train.cooperation import examples
from ddz.train.paired_data import load_shard


def positions(deal, pos, pair):
    """At most one sampled decision per deal, chosen without seeing any outcomes."""
    old, new = pair[:, 0, 15], pair[:, 1, 15]
    swap = ((old == 13) & (new == 14)) | ((old == 14) & (new == 13))
    # Keep the incumbent quad. If the incumbent used the rocket, compare
    # against the highest legal quad so that counterplay risk is minimal.
    return first_swaps(deal, pos, swap, pair[:, 1, 16].astype(int))


def possible_counters(unseen, sizes, ranks):
    """Upper bound on different stronger quads, using only the landlord's view."""
    higher = (np.arange(13) > ranks[:, None]) & (unseen[:, :13] == 4)
    return higher.sum(1) * (sizes.max(1) >= 4)


def recapture_trace(seed, picks, pos, score):
    """Replay a countered quad through settlement, including both farmer seats."""
    env = replay(seed, picks[:pos])
    landlord = env.landlord
    kinds = []
    for pick in picks[pos:]:
        seat, = env.pending()
        move = env.legal(seat)[pick]
        if seat != (landlord+len(kinds)) % 3:
            raise ValueError('Unexpected play order')
        kinds.append(move.kind)
        result = env.step({seat: move})
        if result.done:
            break
    if (not kinds or kinds[0] != ActionKind.BOMB or ActionKind.BOMB not in kinds[1:3]
            or not result.done or result.liveness_fault or len(kinds) != len(picks)-pos
            or int(result.reward[landlord]) != score):
        raise ValueError('Invalid counter-bomb continuation')
    # A farmer can go out before the landlord can play again. Otherwise
    # distinguish a rocket from a covering quad or a deliberate pass.
    if len(kinds) <= 3:
        return 'farmer_out'
    if kinds[3] != ActionKind.ROCKET:
        return 'other_quad' if kinds[3] == ActionKind.BOMB else 'pass'
    if len(kinds) == 4:
        return 'rocket_finish'
    if kinds[4:6] != [ActionKind.PASS]*2 or len(kinds) < 7:
        raise ValueError('Missing free lead after rocket')
    # Count another free lead or going out on that lead as sustained control.
    if len(kinds) == 7 or kinds[7:9] == [ActionKind.PASS]*2:
        return 'rocket_chain'
    return 'rocket_contested'


def compare(shard, pool):
    verify_paths({k: v.numpy() for k, v in shard.items()}, 6, bomb_paths=True)
    data = examples(shard, True)
    pair = data['pair'].numpy()
    rows = positions(shard['deal'].numpy(), shard['pos'].numpy(), pair)
    rocket = (pair[rows, 1, 15] == 14).astype(int)
    quad = 1-rocket
    sizes = data['public'].numpy()[rows, 24:26]
    possible = possible_counters(data['cards'].numpy()[rows, 6], sizes, pair[rows, quad, 16])
    # Replay both farmer seats. Actual responses are outcomes, never inputs
    # to the choice of position, quad or public risk category.
    traces = {k: shard[k][rows] for k in ('traces', 'pos', 'deal')}
    replies = counter_bombs(traces, data['pair'][rows], pool).numpy()
    idx = np.arange(len(rows))
    counter = replies[idx, quad].astype(bool)
    if replies[idx, rocket].any() or (counter & (possible == 0)).any():
        raise ValueError('Counter-bomb impossible under public information')
    raw = 2 * data['raw'].numpy().astype(np.int64)
    follow = np.full(len(rows), 'unopposed', dtype='U20')
    for i in np.flatnonzero(counter):
        j = rows[i]
        moves = shard['traces'][j, quad[i]]
        follow[i] = recapture_trace(training_seed(int(shard['deal'][j]), True),
                                    moves[moves >= 0].tolist(), int(shard['pos'][j]), raw[j, quad[i]])
    return dict(deal=shard['deal'].numpy()[rows], original_quad=rocket == 1,
                follow=follow,
                high=data['unit'].numpy()[rows] >= 4, short=sizes.min(1) <= 2,
                four=(sizes == 4).any(1),
                possible=possible, countered=counter,
                rocket=raw[rows, rocket], quad=raw[rows, quad])


def summarize(data):
    quad, rocket = data['quad'], data['rocket']
    possible = data['possible'] > 0
    original = data['original_quad']
    if len(np.unique(data['deal'])) != len(quad):
        raise ValueError('Repeated rocket decision on one deal')
    groups = dict(all=np.ones_like(possible), original_quad=original, original_rocket=~original,
                  no_counter_possible=~possible, counter_possible=possible,
                  original_quad_safe=original & ~possible, original_quad_exposed=original & possible,
                  high=data['high'], short=data['short'],
                  possible_with_four=possible & data['four'],
                  possible_without_four=possible & ~data['four'],
                  observed_counter=data['countered'])
    groups.update({name: data['follow'] == name for name in
                   ('farmer_out', 'pass', 'other_quad', 'rocket_finish', 'rocket_chain', 'rocket_contested')})
    out = {}
    for key, mask in groups.items():
        q, r = quad[mask], rocket[mask]
        diff = r-q
        out[key] = dict(deals=len(q), countered=int(data['countered'][mask].sum()),
                        quad_wins=int((q > 0).sum()), quad_score=int(q.sum()), rocket_score=int(r.sum()),
                        quad_losses_64=int((q <= -64).sum()), rocket_losses_64=int((r <= -64).sum()),
                        landlord_delta=int(diff.sum()), better=int((diff > 0).sum()),
                        worse=int((diff < 0).sum()), gained=int(((q < 0) & (r > 0)).sum()),
                        lost=int(((r < 0) & (q > 0)).sum()),
                        score=statistics(diff, 4000) if len(q) >= 2 else None)
    return out


def audit(folder):
    info = json.loads((folder/'manifest.json').read_text())
    cfg = info['settings']
    if not (cfg.get('bomb_paths') and cfg.get('landlord') and cfg.get('width') == 6):
        raise ValueError('Expected matched landlord bomb paths')
    split(info, len(info['shards']))  # Verify disjoint deal ranges and opponent rotations.
    pool = _ddz_cpp.EnvPool(2, 256, False)
    rows = []
    for meta in info['shards']:
        block = compare(load_shard(folder, meta), pool)
        if ((block['deal'] < meta['start']) | (block['deal'] >= meta['start']+meta['deals'])).any():
            raise ValueError('Unexpected deal range')
        rows.append(block)
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return dict(continuation=cfg['continuation'], sha256=[r['sha256'] for r in info['shards']],
                deals=sum(r['deals'] for r in info['shards']), score='landlord_rocket_minus_quad',
                groups=summarize(data))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    result = audit(args.folder)
    atomic_json(args.folder/'rocket-audit.json', result)
    for name, group in result['groups'].items():
        print(name, group['deals'], group['countered'], group['landlord_delta'],
              group['gained'], group['lost'], (group['score'] or {}).get('ci95'))


if __name__ == '__main__':
    main()
