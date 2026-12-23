"""Verify bid trials, including duplicate-table accounting and paired uncertainty."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.cli.bench_auction import scores, variants
from ddz.cli.review_cooperation import replay
from ddz.eval.assets import digest
from ddz.nn.auction import GROUPS
from ddz.train.arena import DEV_BASE, statistics
from ddz.train.champion import RULE, atomic_json


def verify(folder):
    meta = json.loads((folder/'summary.json').read_text())
    path = folder/'tables.jsonl'
    arms = variants()
    if (meta['rule'] != RULE or meta['arms'] != arms or list(meta['arms']) != list(arms)
            or tuple(meta['groups']) != GROUPS or meta['opponent'] not in ('native', 'fixed')
            or meta['offset'] < 0 or meta['offset']+meta['count'] > 1 << 62
            or meta['tables_sha256'] != digest(path)):
        raise ValueError('Wrong auction trial or checksum')
    pool = _ddz_cpp.EnvPool(8, 256, False)
    raw, pending = [], []
    count = 0
    with path.open() as f:
        for i, line in enumerate(f):
            cluster = json.loads(line)
            if (cluster['seed'] != DEV_BASE+meta['offset']+i
                    or any(t['rule_id'] != RULE for t in cluster['tables'])
                    or len({tuple(t['picks']) for t in cluster['tables']}) != len(cluster['tables'])):
                raise ValueError('Wrong auction seed, rule or duplicate table')
            s = scores(cluster, len(arms))
            if meta['opponent'] == 'native' and (s[0] or len(set(cluster['indices'][0])) != 1):
                raise ValueError('Native control was not identical across seats')
            raw.append(s)
            count += len(cluster['tables'])
            pending.extend(cluster['tables'])
            if len(pending) >= 2048:
                replay(pool, pending[:2048])
                pending = pending[2048:]
    if pending:
        replay(pool, pending)
    if count != meta['tables'] or len(raw) != meta['count']:
        raise ValueError('Wrong number of auction tables')
    raw = np.asarray(raw)
    for i, name in enumerate(arms):
        saved = meta['results'][name]
        delta = raw[:, i] - raw[:, 0]
        if (saved['mean'] != float(raw[:, i].mean())
                or saved['change'] != statistics(delta, saved['change']['resamples'])):
            raise ValueError(f'Wrong auction result for {name}')
    return dict(source=meta['tables_sha256'], deals=len(raw), distinct_tables=count,
                assignments=len(raw)*6*len(arms), opponent=meta['opponent'],
                full_vs_half=statistics(raw[:, -1]-raw[:, -2], meta['results']['full']['change']['resamples']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    for folder in args.folders:
        report = verify(folder)
        atomic_json(folder/'audit.json', report)
        print(folder, report['distinct_tables'], 'verified from', report['assignments'], 'assignments', flush=True)


if __name__ == '__main__':
    main()
