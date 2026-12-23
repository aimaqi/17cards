"""P5 replay search and auxiliary policy updates on completed training deals."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from ddz.cli.bench_search import finish, positions
from ddz.env.types import ActorBatch, CSR
from ddz.eval.assets import digest
from ddz.obs.csr import segment_log_softmax
from ddz.obs.encoder import Encoder
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.train.league import P5_OFFSET, deal_seed

ROLES = ('landlord', 'farmer_down', 'farmer_up')


def profiles():
    return [load_search_profile(name) for name in ('landlord4', 'focus3')]


def teacher_info():
    landlord, farmers = profiles()
    path = Path(__file__).resolve().parents[2] / landlord.opponent_model
    return dict(landlord=landlord.profile_hash(), farmers=farmers.profile_hash(), opponent=digest(path))


def roots(episodes, generation, count):
    """Draw one decision per deal, stratified by actual role, before looking at returns."""
    rng = np.random.default_rng([5, generation])
    rows = sorted(episodes, key=lambda r: r['episode_id'])
    rng.shuffle(rows)
    taken = Counter()
    for row in rows:
        role = min(ROLES, key=lambda r: taken[r])
        seat = (row['landlord'] + ROLES.index(role)) % 3
        if row['seat_policy'][seat] != 0:
            continue
        options = [(p, v, a) for p, v, a in positions(row) if v.seat == seat]
        if not options:
            continue
        pos, view, legal = options[rng.integers(len(options))]
        taken[role] += 1
        yield role, row['seed'], row['picks'][:pos], view, legal
        if min(taken[r] for r in ROLES) >= count:
            break


def label(root, teacher, pure):
    role, seed, prefix, view, legal = root
    d = teacher.analyze(view, legal, rng=np.random.default_rng([5, seed]))
    r = dict(role=role, seed=seed, prefix=prefix, mode=d.mode, worlds=d.worlds_completed,
             accepted=False, switched=False)
    if (d.mode not in ('landlord_paths', 'rollout', 'endgame_enum', 'endgame_sample')
            or d.discarded_batches or d.worlds_completed <= 0 or not d.candidates
            or (d.mode == 'rollout' and d.worlds_completed < teacher.profile.max_worlds)):
        return r
    prior = d.candidates[0].action
    r.update(prior=legal.index(prior), choice=legal.index(d.action), switched=d.action != prior)
    # Same deal, prefix and greedy continuation on both branches. Private cards
    # are used only by the environment, never to choose the search action.
    if r['switched']:
        r['before'] = finish(seed, prefix, prior, pure)
        r['after'] = finish(seed, prefix, d.action, pure)
        if r['after'] < r['before']:
            return r
        r['mix'] = .5 if r['after'] > r['before'] else .15
    else:
        r['mix'] = .025
    r['accepted'] = True
    return r


def update_policy(learner, policy, examples):
    """One bounded auxiliary step, with full legal support from the frozen behavior actor."""
    views, legal, records = zip(*examples)
    enc = Encoder()
    b = enc.actor(views, full_history=policy.cfg.uses_gru)
    device = learner.device
    obs = ActorBatch(*(t.to(device) for t in (b.cards, b.public, b.hist, b.mask)))
    a = enc.actions(legal)
    csr = CSR(a.rec.to(device), a.offsets.to(device))
    with torch.no_grad():
        h = policy.encode(obs)
        prior = segment_log_softmax(policy._play(h, obs, csr, None), csr.offsets).exp()
        target = prior.clone()
        for i, r in enumerate(records):
            lo, hi = int(a.offsets[i]), int(a.offsets[i+1])
            if not r['accepted'] or not 0 <= r['choice'] < hi-lo or not 0 < r['mix'] <= .5:
                raise ValueError('Invalid search label')
            target[lo:hi] *= 1-r['mix']
            target[lo + r['choice']] += r['mix']
    learner.optimizer.zero_grad(set_to_none=True)
    logits = learner.model.logits(h, obs, csr)
    logp = segment_log_softmax(logits, csr.offsets)
    loss = -(target * logp).sum() / len(records)
    if not torch.isfinite(loss):
        raise FloatingPointError('Invalid search loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(learner.model.actor.parameters(), .25, error_if_nonfinite=True)
    learner.optimizer.step()
    return dict(loss=loss.item(), grad_norm=norm.item(), steps=1)


def distill(learner, policy, episodes, generation, count, folder):
    start = time.perf_counter()
    landlord, farmers = (SearchPolicy(policy, p, device=learner.device) for p in profiles())
    pure = SearchPolicy(policy, load_search_profile('none'), device=learner.device)
    records, examples = [], []
    for root in roots(episodes, generation, count):
        r = label(root, landlord if root[0] == 'landlord' else farmers, pure)
        records.append(r)
        if r['accepted']:
            examples.append((root[3], root[4], r))
    stats = dict(attempts=len(records), labels=len(examples), steps=0,
                 roles=dict(Counter(r['role'] for _, _, r in examples)),
                 switched=sum(r['switched'] for r in records),
                 accepted_changes=sum(r['switched'] for _, _, r in examples),
                 improved=sum(r['switched'] and r['after'] > r['before'] for _, _, r in examples))
    if examples:
        stats.update(update_policy(learner, policy, examples))
    with (folder / 'search.jsonl').open('a') as f:
        for r in records:
            print(json.dumps(dict(generation=generation, **r), allow_nan=False), file=f)
    return dict(**stats, seconds=time.perf_counter()-start)


def audit(folder, summary, pool):
    """Check frozen-seat usage and keep search labels out of PPO throughput counts."""
    manifest = json.loads((folder / 'manifest.json').read_text())
    league = summary['league']
    versions = league['versions']
    hashes = [versions[str(pid)]['file_sha256'] for pid in league['champion_ids']]
    if (hashes != [sha for _, sha in pool['files']] or league['deal_offset'] != P5_OFFSET
            or not summary['frozen_seats_by_source'].get('champion')):
        raise ValueError('Champion pool mismatch')
    events = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
    batches = {e['gen']: e['search'] for e in events if 'search' in e}
    expected = range(summary['first_generation'], summary['last_generation']+1, pool['interval'])
    if list(batches) != list(expected):
        raise ValueError('Missing search update')
    path = folder / 'search.jsonl'
    labels = [json.loads(line) for line in path.read_text().splitlines()]
    by_gen = {e['gen']: e for e in events}
    for g, batch in batches.items():
        event = by_gen[g]
        seeds = {deal_seed(manifest['seed'], i + P5_OFFSET)
                 for i in range(event['first_episode_id'], event['next_episode_id'])}
        rows = [r for r in labels if r['generation'] == g]
        actual = {r['seed'] for r in rows}
        if (len(actual) != len(rows) or not actual <= seeds or len(rows) != batch['attempts']
                or Counter(r['role'] for r in rows) != {k: pool['per_role'] for k in ROLES}
                or Counter(r['role'] for r in rows if r['accepted']) != batch['roles']):
            raise ValueError('Search labels do not match the training deals and roles')
    accepted = [r for r in labels if r['accepted']]
    changes = [r for r in accepted if r['switched']]
    roles = Counter(r['role'] for r in accepted)
    counts = Counter(r['generation'] for r in accepted)
    if (not accepted or any(r['after'] < r['before'] for r in changes)
            or len(labels) != sum(b['attempts'] for b in batches.values())
            or any(counts[g] != b['labels'] or b['steps'] != int(bool(b['labels']))
                   or not np.isfinite([b.get('loss', 0), b.get('grad_norm', 0)]).all()
                   for g, b in batches.items())):
        raise ValueError('Invalid search update')
    return dict(steps=sum(b['steps'] for b in batches.values()), attempts=len(labels),
                labels=len(accepted), roles=dict(roles), switched=sum(r['switched'] for r in labels),
                accepted_changes=len(changes), improved=sum(r['after'] > r['before'] for r in changes),
                seconds=sum(b['seconds'] for b in batches.values()), sha256=digest(path))
