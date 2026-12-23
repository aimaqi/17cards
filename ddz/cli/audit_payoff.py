"""Independently replay archived PASS/cover pairs and check the supervised columns."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from ddz.cli.bench_search import replay as prefix_env
from ddz.cli.response_data import paired_labels
from ddz.train.arena import replay
from ddz.nn.matchup import behavior


def audit(path):
    data = torch.load(path, weights_only=True, map_location='cpu')
    count = 0
    histories = []
    with path.with_suffix('.jsonl').open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            base, alt = row['base'], row['alternative']
            if base['rule_id'] != 'classic_rob_v1' or alt['rule_id'] != base['rule_id']:
                raise ValueError('Wrong response rule')
            replay(base)
            replay(alt)
            pos, cover = row['pos'], row['cover']
            y = paired_labels(base, alt, pos, cover)
            env = prefix_env(base['seed'], base['picks'][:pos])
            view = env.observe(env.landlord)
            legal = env.legal(env.landlord)
            if 'behavior' in data:
                histories.append(view.hist[view.mask])
            if (base['seed'] != data['seed'][i].item() or env.pending() != (env.landlord,)
                    or pos != int(data['pos'][i]) or cover != int(data['cover'][i])
                    or legal[0].n or y != data['payout'][i].tolist()
                    or not np.array_equal(data['move'][i], legal[cover].to_numpy())
                    or not np.array_equal(data['cards'][i], view.cards)
                    or not np.array_equal(data['public'][i], view.public)):
                raise ValueError(f'Replay mismatch: {path}, {i}')
            count += 1
    if len(data['seed']) != count:
        raise ValueError('Truncated archive')
    if histories:
        lengths = np.array([len(h) for h in histories])
        mask = np.arange(lengths.max())[None, :] < lengths[:, None]
        hist = np.zeros((*mask.shape, 20), np.uint8)
        hist[mask] = np.concatenate(histories)
        if not np.array_equal(behavior(hist, mask), data['behavior'].numpy()):
            raise ValueError('Behavior features do not match public histories')
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--workers', default=4, type=int)
    args = parser.parse_args()
    info = json.loads((args.data/'manifest.json').read_text())
    files = [args.data/f'{i:04}.pt' for i in range(len(info['shards']))]
    with get_context('spawn').Pool(args.workers) as pool:
        counts = list(pool.imap(audit, files))
    if counts != [s['rows'] for s in info['shards']]:
        raise ValueError('Wrong row counts')
    print(json.dumps(dict(pairs=sum(counts), tables=2*sum(counts))))


if __name__ == '__main__':
    main()
