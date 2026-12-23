"""Integrity and bounded-memory loading for matched settlement datasets."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO

import torch


def load_shard(folder, row):
    path = folder / row['file']
    data = path.read_bytes()
    if sha256(data).hexdigest() != row['sha256']:
        raise ValueError(f'Wrong checksum for {path}')
    return torch.load(BytesIO(data), map_location='cpu', weights_only=True)


def take(batch, ix):
    return {k: t[ix] for k, t in batch.items()}


def read_rows(folder, shards, device, prepare):
    """Keep one CPU shard in flight. Do not duplicate the full dataset for concatenation."""
    n = sum(r['rows'] for r in shards)
    if n < 1:
        raise ValueError('Empty training partition')
    result = {}
    i = 0
    for row in shards:
        b = load_shard(folder, row)
        if (len(b['deal']) != row['rows'] or b['deal'].min() < row['start']
                or b['deal'].max() >= row['start']+row['deals']):
            raise ValueError('Unexpected training deal range or row count')
        fields = prepare(b)
        size = row['rows']
        if not result:
            result = {k: v.new_empty((n, *v.shape[1:]), device=device) for k, v in fields.items()}
        if fields.keys() != result.keys():
            raise ValueError('Inconsistent fields')
        for k, v in fields.items():
            dest = result[k][i:i+size]
            if dest.shape != v.shape or dest.dtype != v.dtype:
                raise ValueError(f'Inconsistent training column {k}')
            dest.copy_(v)
        i += size
        del b, fields
    return result
