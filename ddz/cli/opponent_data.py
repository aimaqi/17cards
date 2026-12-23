"""Collect completed self-play labels for the landlord's separate hand estimator."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.env.types import ActorBatch
from ddz.train.arena import greedy, load_policy
from ddz.train.league import deal_seed


@torch.no_grad()
def collect(pool, actor, device, start, count):
    specs = [_ddz_cpp.EpisodeSpec(i, deal_seed(4242, (1 << 53) + i), 'classic_rob_v1', [0]*3)
             for i in range(start, start + count)]
    pool.reset_generation(specs)
    while not pool.is_done():
        b, = pool.gather_batches(True, 16)
        picks = greedy(actor, b, device, device.type == 'cuda' and torch.cuda.is_bf16_supported(), False)
        pool.step_batches(b['slot_ids'], b['seats'], picks, np.zeros(len(picks), np.float32))
    raw = pool.build_train_batch(True, 16, True)
    if raw['num_liveness_faults'] or raw['num_episodes'] != count:
        raise RuntimeError('Incomplete self-play shard')
    rows = (raw['public'][:, 3] == 1) & (raw['public'][:, 15] == 1)
    obs = ActorBatch(*(torch.from_numpy(raw[k][rows]).to(device)
                       for k in ('cards', 'public', 'hist', 'mask')))
    with torch.amp.autocast('cuda', dtype=torch.bfloat16,
                            enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported()):
        beta = actor.belief_head(actor.encode(obs))
    # Only the label is taken from the postgame training state.
    return dict(cards=obs.cards.cpu(), public=obs.public.cpu(), hist=obs.hist.cpu(),
                mask=obs.mask.cpu(), beta=beta.cpu().float(),
                label=torch.from_numpy(raw['private'][rows, 0].copy()),
                deal=torch.from_numpy(raw['episode_ids'][rows]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--shards', type=int, default=72)
    p.add_argument('--batch', type=int, default=512)
    a = p.parse_args()
    if min(a.shards, a.batch) < 1 or a.shards*a.batch >= 1 << 48:
        p.error('Invalid collection size')
    torch.set_num_threads(1)
    device = torch.device(a.device)
    actor, meta = load_policy(a.policy, device)
    pool = _ddz_cpp.EnvPool(8, 64, False)
    a.out.mkdir(parents=True, exist_ok=False)
    rows = 0
    for i in range(a.shards):
        data = collect(pool, actor, device, i*a.batch, a.batch)
        rows += len(data['label'])
        torch.save(data, a.out/f'{i:04d}.pt')
        if i == 0 or (i+1)%8 == 0:
            print(i+1, 'shards', rows, 'positions', flush=True)
    (a.out/'data.json').write_text(json.dumps(dict(policy=meta, rows=rows, batch=a.batch,
                                                 shards=a.shards), indent=2))


if __name__ == '__main__':
    main()
