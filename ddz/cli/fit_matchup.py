"""Full-feedback offline policy optimization on pass/cover forks and search returns."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ddz.cli.bench_styles import TEAMS
from ddz.cli.matchup_data import seeds_for
from ddz.eval.assets import digest
from ddz.nn.matchup import MatchupNet, RISK, SCHEMA, restore
from ddz.nn.response import actor_key, features, stake
from ddz.search.deadline import load_search_profile
from ddz.train.arena import load_policy, play_indices


def read(root, manifest):
    batches, offsets = [], []
    total = 0
    shards = manifest['shards']
    if len(shards) != 3*manifest['groups'] or tuple(manifest['teams']) != TEAMS:
        raise ValueError('Incomplete matchup data')
    for i, row in enumerate(shards):
        path = root/f'{i:04}.pt'
        if (digest(path) != row['sha256'] or digest(path.with_suffix('.jsonl')) != row['log']
                or divmod(i, 3) != (row['group'], row['team'])):
            raise ValueError('Incorrect shard or team')
        b = torch.load(path, map_location='cpu', weights_only=True)
        seeds = seeds_for(manifest['offset'], row['group'], row['team'], manifest['batch'])
        if not set(b['seed'].tolist()).issubset(seeds) or len(b['seed']) != row['rows']:
            raise ValueError('Seed outside this training group')
        offsets.append(total)
        total += row['rows']
        pub = b['public']
        x = features(*(b[k] for k in ('h', 'cards', 'public', 'move', 'gap')))
        unit = stake(pub)
        group = torch.full_like(unit, row['group'], dtype=torch.long)
        team = torch.full_like(group, row['team'])
        batches.append((x, b['behavior'], b['payout']/unit[:, None], unit, b['gap'],
                        pub[:, 35:38].sum(1) >= 2, group, team))
    return tuple(torch.cat(col) for col in zip(*batches, strict=True)), offsets


def search_targets(root, data, manifest, offsets, train_groups):
    summary = json.loads((root/'summary.json').read_text())
    path = root/'pairs.jsonl'
    if (summary['actor'] != manifest['policy']['sha256'] or tuple(summary['teams']) != TEAMS
            or summary['profile'] != load_search_profile('landlord4').profile_hash()
            or digest(path) != summary['sha256']):
        raise ValueError('Search teacher or archive mismatch')
    seen, idx, returns = set(), [], []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        i, j, seed, pos = (row[k] for k in ('shard', 'index', 'seed', 'pos'))
        if (not 0 <= i < 3*train_groups or not 0 <= j < manifest['shards'][i]['rows']
                or seed in seen or len(row['runs']) != 3):
            raise ValueError('Repeated or out-of-training search target')
        seen.add(seed)
        pair = json.loads((data/f'{i:04}.jsonl').read_text().splitlines()[j])
        if pair['base']['seed'] != seed or pair['pos'] != pos:
            raise ValueError('Wrong search root')
        prefix = pair['base']['picks'][:pos]
        for runs in row['runs']:
            rewards = []
            for action, r in zip((0, pair['cover']), runs, strict=True):
                if r['picks'][:pos+1] != prefix+[action]:
                    raise ValueError('Changed public prefix or root action')
                result = play_indices(seed, 'classic_rob_v1', r['picks'])
                if result['liveness_fault'] or r['score'] != result['reward'][result['landlord']]:
                    raise ValueError('Wrong search payout')
                rewards.append(r['score'])
            idx.append(offsets[i]+j)
            returns.append(rewards)
    if not seen or len(seen) != summary['deals']:
        raise ValueError('Incomplete search labels')
    return torch.tensor(idx), torch.tensor(returns)


def objective(pred, y, gap, high):
    """Direct expected-utility gradient with a KL anchor to the original actor."""
    severe = (-y-1.).relu()
    utility = y - RISK * severe
    advantage = (utility[:, 1]-utility[:, 0]).clamp(-8., 8.)
    logit = pred[:, 4]
    prob = logit.sigmoid()
    prior = (gap/4.).clamp(-5., 5.)
    kl = prob*(logit-prior) + F.softplus(prior)-F.softplus(logit)
    policy = -prob*advantage + .35*kl
    value = (pred[:, :2]-y).square().mean(1)
    downside = (pred[:, 2:4]-severe).square().mean(1)
    return (1.+high) * (value + .5*downside + 2.*policy)


@torch.no_grad()
def assess(model, data, ids):
    x, evidence, y, unit, gap, high, _, team = (v[ids] for v in data)
    pred, weights, experts = model.predict(x, evidence)
    report = {}
    for key, mask in [('all', torch.ones_like(high)), ('high', high),
                      *[(n, high & (team == i)) for i, n in enumerate(TEAMS)]]:
        if not mask.any():
            continue
        target = y[mask]
        value = pred[mask]
        original = (gap[mask] > 0).long()
        pick = (value[:, 4] > .5).long()
        risk = (-target-1.).relu()
        payout = target * unit[mask, None]
        index = torch.arange(len(target), device=ids.device)
        err = value[:, :2]-target
        uniform = experts[mask, :, :2].mean(1)-target
        report[key] = dict(count=int(mask.sum()),
            identification=float((weights[mask].argmax(1) == team[mask]).float().mean()),
            normalized_rmse=float(err.square().mean().sqrt()),
            uniform_rmse=float(uniform.square().mean().sqrt()),
            raw_mae=float((err*unit[mask, None]).abs().mean()),
            risk_mae=float((value[:, 2:4]-risk).abs().mean()),
            policy_gain=int((payout[index, pick]-payout[index, original]).sum()),
            policy_changes=int((pick != original).sum()))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--search', type=Path, required=True)
    p.add_argument('--policy', type=Path, default=Path('runs/p4/pilot01/champion.pt'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=18)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    torch.manual_seed(483)
    torch.set_num_threads(1)
    actor, meta = load_policy(a.policy, torch.device('cpu'))
    info = json.loads((a.data/'manifest.json').read_text())
    if meta['sha256'] != info['policy']['sha256'] or a.epochs < 1 or info['groups'] < 3:
        p.error('Invalid actor or training plan')
    held = max(1, info['groups']//8)
    cutoff = info['groups']-2*held
    data, offsets = read(a.data, info)
    idx, scores = search_targets(a.search, a.data, info, offsets, cutoff)
    data = tuple(t.to(a.device) for t in data)
    x, history, y, unit, gap, high, group, team = data
    fit = torch.where(group < cutoff)[0]
    valid = torch.where((group >= cutoff) & (group < cutoff+held))[0]
    test = torch.where(group >= cutoff+held)[0]
    # Replay full-search forks more often than greedy ones. A counterfactual
    # team switch supplies a return for its expert, never a history label.
    idx = idx.to(x.device)
    extra = scores.to(x.device)/unit[idx, None]
    selected = torch.cat((fit, idx))
    rewards = torch.cat((y[fit], extra))
    labels = torch.cat((team[fit], torch.arange(3, device=x.device).repeat(len(idx)//3)))
    weight = torch.ones(len(selected), device=x.device)
    weight[len(fit):] = min(32., .05*len(fit)/len(idx))
    model = MatchupNet(x.shape[1]).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    best, trace = float('inf'), []
    for epoch in range(a.epochs):
        model.train()
        for batch in torch.randperm(len(selected), device=x.device).split(768):
            rows = selected[batch]
            style, values = model(x[rows], history[rows])
            pred = values[torch.arange(len(rows), device=x.device), labels[batch]]
            rl = objective(pred, rewards[batch], gap[rows], high[rows])
            recognition = F.cross_entropy(style, team[rows], reduction='none')
            loss = (rl * weight[batch] + recognition * (batch < len(fit))).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            mixed, prob, _ = model.predict(x[valid], history[valid])
            # Select by held-out mixture utility and risk, not by the challenge.
            pred = torch.cat((mixed[:, :4], torch.logit(mixed[:, 4:], eps=1e-6)), 1)
            score = float(objective(pred, y[valid], gap[valid], high[valid]).mean()
                          + F.nll_loss(prob.log(), team[valid]))
        if score < best:
            best, checkpoint = score, deepcopy(model.state_dict())
        trace.append(score)
        print(epoch+1, score, flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    path = a.out/'candidate.pt'
    torch.save(dict(schema=SCHEMA, actor_key=actor_key(actor), teams=TEAMS, risk=RISK,
                    inputs=x.shape[1], model=checkpoint), path)
    loaded = restore(path, actor).to(x.device)
    report = dict(source=meta, sha256=digest(path), training_rows=len(fit), high_rows=int(high[fit].sum()),
                  extra_pairs=len(idx), search_weight=float(weight[-1]), validation=trace,
                  best_epoch=trace.index(best)+1, valid=assess(loaded, data, valid),
                  test=assess(loaded, data, test))
    (a.out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report['test'])


if __name__ == '__main__':
    main()
