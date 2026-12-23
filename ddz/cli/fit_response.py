"""Fit a symmetric, zero-intercept gap scale on archived high-stakes follows."""
import argparse
import json
from pathlib import Path

import numpy as np

from ddz.cli.bench_search import replay
from ddz.search.landlord import high_stakes, phase_name


def fit(paths):
    seen, pairs = set(), []
    for path in paths:
        with path.open() as source:
            for line in source:
                row = json.loads(line)
                if row['group'] != 'response':
                    continue
                seed = row['seed']
                if seed in seen:
                    raise ValueError('Repeated calibration deal')
                seen.add(seed)
                env = replay(seed, row['prefix'])
                view = env.observe(env.landlord)
                if tuple(env.pending()) != (env.landlord,) or (
                        not high_stakes(view) or phase_name(view) != 'response'):
                    raise ValueError('Expected high-stakes landlord response')
                # Stake before future bombs and spring, including all seat doubles.
                pub = view.public
                stake = (1 << int(pub[35:38].sum())) * (1+int(pub[41])) * (2+int(pub[44])+int(pub[47]))
                x, y = row['landlord4']['predicted'], row['actual']
                pairs.append(((x[1]-x[0])/stake, (y[1]-y[0])/stake))
    if len(pairs) < 2 or not np.isfinite(pairs).all():
        raise ValueError('Need finite, independent calibration deals')
    x, y = np.array(pairs).T
    if not x.any():
        raise ValueError('No predicted variation')
    slope = float(x @ y / (x @ x))
    return dict(deals=len(pairs), slope=slope, response_gap_scale=round(min(1., max(0., slope)), 2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', type=Path, nargs='+')
    print(json.dumps(fit(p.parse_args().paths)))
