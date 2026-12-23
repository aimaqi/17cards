"""One-stage-at-a-time bid calibration, followed by a disjoint confirmation match."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ddz.nn.export import SPECIALIST_SCHEMAS
from ddz.cli import arena
from ddz.train.arena import load_policy
from ddz.train.checkpoint import save_policy_only

STAGES = ('call', 'rob', 'double')


def adjust(policy, stage, delta):
    """Shift YES relative to NO without changing the play, belief or other bid logits."""
    if stage not in STAGES or not -10 <= delta <= 10:
        raise ValueError('Invalid stage or bid logit shift')
    with torch.no_grad():
        policy.bid_head.fc2.bias[2 * STAGES.index(stage) + 1].add_(delta)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--offset', type=int, default=112_000_000)
    parser.add_argument('--seeds', type=int, default=2048)
    args = parser.parse_args(argv)
    if args.seeds < 2 or args.offset < 0 or args.offset + 5*args.seeds > 2**62:
        parser.error('Invalid development range')
    torch.set_num_threads(1)
    _, meta = load_policy(args.policy, torch.device('cpu'))
    if meta['schema'] in SPECIALIST_SCHEMAS:
        parser.error('Use a base policy for bid calibration')
    if meta['trained_rule'] != 'classic_rob_v1':
        parser.error('Requires classic_rob_v1')
    args.out.mkdir(parents=True, exist_ok=False)

    def evaluate(stage, shift, confirm=False):
        name = f'{stage}{shift:+g}'
        path = args.out/(name+'.pt')
        if not confirm:
            actor, current = load_policy(args.policy, torch.device('cpu'))
            if current['sha256'] != meta['sha256']:
                raise ValueError('Policy changed during sweep')
            adjust(actor, stage, shift)
            save_policy_only(path, actor, meta['trained_rule'], meta['generation'], meta['total_rows'])
        folder = args.out/('confirmation' if confirm else name)
        offset = args.offset + (args.seeds if confirm else 0)
        n = args.seeds * (4 if confirm else 1)
        # Greedy policies differ only in the selected auction output. Free
        # mode keeps play identical and avoids an extra forward per bid.
        arena.main(['--a', str(path), '--b', str(args.policy), '--mode', 'free', '--device',
                    args.device, '--fp32', '--num-seeds', str(n), '--offset', str(offset),
                    '--out', str(folder), '--resamples', '2000'])
        result, _, _ = arena.read_scores(folder)
        if result['B']['sha256'] != meta['sha256']:
            raise ValueError('Wrong baseline')
        s = result['scores']
        return dict(stage=stage, shift=shift, policy=str(path), sha256=result['A']['sha256'],
                    mean=s['mean_diff'], ci95=s['ci95'], offset=offset, seeds=n)

    trials = [evaluate(stage, sign*amount)
              for stage, amount in zip(STAGES, (1., 1.5, .75)) for sign in (-1, 1)]
    winner = max(trials, key=lambda r: r['mean'])
    confirmation = evaluate(winner['stage'], winner['shift'], True)
    if confirmation['sha256'] != winner['sha256']:
        raise ValueError('Confirmation policy differs from selection')
    data = dict(source=meta, trials=trials, confirmation=confirmation,
                passed=winner['mean'] > 0 and confirmation['ci95'][0] > 0)
    (args.out/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
