"""P6 cold start. Each public position has one target shared by both students."""
from __future__ import annotations

from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ddz import _ddz_cpp
from ddz.cli.bench_focus import paired_gaps
from ddz.cli.bench_search import positions, replay
from ddz.cli.distill_search import confirmed
from ddz.env.rules import value_support
from ddz.env.types import ActorBatch, CSR, Phase
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.eval.perfect import PerfectDou
from ddz.eval.public import fixed_bid
from ddz.nn.model import Model, load_arch_config
from ddz.obs.csr import segment_log_softmax, segment_owner
from ddz.obs.encoder import Encoder
from ddz.search.deadline import SearchPolicy, load_search_profile
from ddz.search.endgame import should_use_endgame
from ddz.train import arena
from ddz.train.league import deal_seed
from ddz.train.learner import _compute_belief_loss, balanced_minibatches

RULE = 'classic_rob_v1'
ARCHES = ('unified_v1', 'unified_v1_small')
OPPONENTS = ('douzero-adp', 'douzero-wp', 'perfectdou')
ROLES = ('landlord', 'farmer_down', 'farmer_up')


def seed(split, i):
    """Nonoverlapping ranges of the training permutation, below the arena seeds."""
    if not 0 <= i < 2**40:
        raise ValueError('Episode index out of range')
    return deal_seed(4242, (1 << 58) + ('search', 'validation', 'train').index(split) * 2**40 + i)


def opponent(name, device):
    if name == 'perfectdou':
        return closing(PerfectDou(8))
    return nullcontext(DouZero(name, device))


def search_target(cluster, role, search):
    """Select a teacher turn before inspecting scores. Verify changes on fresh worlds."""
    s = cluster[0]['seed']
    opts = [(r, p, v, a) for r in cluster[:6] for p, v, a in positions(r)
            if r['seat_policy'][v.seat] == 0 and (v.seat - r['landlord']) % 3 == role
            and not should_use_endgame(v)]
    if not opts:
        return None
    row, pos, view, legal = opts[np.random.default_rng([61, s]).integers(len(opts))]
    d = search.analyze(view, legal, rng=np.random.default_rng([62, s]))
    prior, choice = row['picks'][pos], legal.index(d.action)
    complete = (d.mode == 'rollout' and not d.discarded_batches and d.elapsed_ms < 3000
                and d.worlds_completed == search.profile.max_worlds and d.candidates
                and d.candidates[0].action == legal[prior])
    record = dict(seed=s, role=ROLES[role], prefix=row['picks'][:pos], prior=prior, choice=choice,
                  worlds=d.worlds_completed, ms=d.elapsed_ms, accepted=False)
    if complete and choice != prior:
        gaps = paired_gaps(view, legal, [legal[prior], d.action], search, search.profile, s, batches=1)
        record.update(accepted=confirmed(gaps), mean=float(gaps.mean()), se=float(gaps.std(ddof=1)/16))
    return record


def search_labels(teacher, identity, folder: Path, count):
    if not 0 < count <= 512:
        raise ValueError('Expected 1 to 512 roots per opponent')
    folder.mkdir(parents=True, exist_ok=False)
    profile = load_search_profile('adaptive3')
    engine = SearchPolicy(teacher, profile, device='cuda')
    engine.warmup()
    pool = _ddz_cpp.EnvPool(8, (7 * count + 7) // 8, False)
    path = folder / 'search.jsonl'
    stats, sources = Counter(), {}
    with path.open('x') as output:
        for j, name in enumerate(OPPONENTS):
            seeds = [seed('search', j * count + i) for i in range(count)]
            with opponent(name, engine.device) as other:
                sources[name] = other.meta
                rows = arena.play_batch(pool, (teacher, other), seeds, 'shared', engine.device, False)
            for i in range(count):
                cluster = rows[7*i:7*i+7]
                arena.paired_score(cluster, 'shared')
                r = search_target(cluster, i % 3, engine)
                if r is not None:
                    stats['roots'] += 1
                    stats['checked'] += int('mean' in r)
                    stats['accepted'] += int(r['accepted'])
                    print(json.dumps(dict(opponent=name, **r), allow_nan=False), file=output, flush=True)
                if (i+1) % 24 == 0 or i+1 == count:
                    print(name, i+1, dict(stats), flush=True)
    report = dict(teacher=identity, profile=profile.profile_hash(), opponents=sources, per_opponent=count,
                  stats=stats, sha256=digest(path))
    (folder / 'search.json').write_text(json.dumps(report, indent=2, allow_nan=False))


@dataclass
class Targets:
    obs: ActorBatch
    legal: CSR
    owner: torch.Tensor
    probs: torch.Tensor
    picks: torch.Tensor
    private: torch.Tensor
    belief: torch.Tensor
    returns: torch.Tensor


def search_examples(folder, identity, device):
    meta = json.loads((folder / 'search.json').read_text())
    path = folder / 'search.jsonl'
    if (meta['teacher'] != identity or meta['profile'] != load_search_profile('adaptive3').profile_hash()
            or meta['sha256'] != digest(path)):
        raise ValueError('Mismatched search labels')
    allowed = {seed('search', i) for i in range(len(OPPONENTS) * meta['per_opponent'])}
    views, actions, targets = [], [], []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        allowed.remove(r['seed'])
        if not r['accepted']:
            continue
        env = replay(r['seed'], r['prefix'])
        seat, = env.pending()
        legal = env.legal(seat)
        if (env.phase != Phase.PLAY or r['choice'] == r['prior'] or r['mean'] <= r['se']
                or not 0 <= r['choice'] < len(legal) or not 0 <= r['prior'] < len(legal)):
            raise ValueError('Invalid search example')
        views.append(env.observe(seat))
        actions.append(legal)
        targets.append((r['prior'], r['choice']))
    if not views or len(views) != meta['stats']['accepted']:
        raise ValueError('No verified search changes or incomplete labels')
    enc = Encoder()
    obs = ActorBatch(*(x.to(device) for x in vars(enc.actor(views)).values()))
    legal = CSR(*(x.to(device) for x in vars(enc.actions(actions)).values()))
    return obs, legal, legal.offsets[:-1, None].long() + torch.tensor(targets, device=device)


def align(raw, traces):
    """Map teacher actions to C++ replay order. Each slot holds exactly one deal."""
    slots, seats, lengths, scores, beta, picks, played = (np.concatenate(x) for x in zip(*traces))
    source = 3 * slots + seats
    dest = 3 * raw['episode_ids'] + raw['seats']
    order = np.empty(len(dest), dtype=np.int64)
    order[dest.argsort(kind='stable')] = source.argsort(kind='stable')
    offsets = raw['offsets']
    sizes = np.diff(offsets)
    if not np.array_equal(source[order], dest) or not np.array_equal(lengths[order], sizes):
        raise RuntimeError('Teacher and replay rows disagree')
    starts = np.cumsum(lengths, dtype=np.int64) - lengths
    rec = np.arange(len(scores)) + np.repeat(starts[order] - offsets[:-1], sizes)
    logits = scores[rec]
    maxima = np.maximum.reduceat(logits, offsets[:-1])
    if (not np.array_equal(raw['picks'], played[order])
            or not np.array_equal(maxima, logits[offsets[:-1] + picks[order]])):
        raise RuntimeError('Teacher action or executed move differs from replay')
    return logits, beta[order], picks[order]


@torch.no_grad()
def collect(teacher, other, split, start, tables, device):
    """Stream complete teacher games. Only teacher seats produce training labels."""
    pool = _ddz_cpp.EnvPool(12, (tables + 11) // 12, False)
    plan = []
    for i in range(tables):
        seats = [0, 0, 0]
        if other is not None:
            # Rotate both solo and team lineups independently of the deal.
            seats = [int((s == i % 3) == bool(i % 2)) for s in range(3)]
        plan.append(_ddz_cpp.EpisodeSpec(i, seed(split, start+i), RULE, seats))
    pool.reset_generation(plan)
    traces = []
    while not pool.is_done():
        batches = pool.gather_batches(True, 16)
        parts = []
        for b in batches:
            if b['policy_id'] == 1:
                parts.append(other.choose(b))
                continue
            obs, legal = arena.actor_inputs(teacher, b, device)
            logits, beta = teacher(obs, legal)
            scores = logits.cpu().numpy()
            offsets = b['offsets']
            lengths = np.diff(offsets)
            maxima = np.maximum.reduceat(scores, offsets[:-1])
            best = np.where(scores == np.repeat(maxima, lengths), np.arange(len(scores)), len(scores))
            picks = (np.minimum.reduceat(best, offsets[:-1]) - offsets[:-1]).astype(np.int32)
            # Include both shared and free bidding trajectories, but always teach
            # the native P5-3 bid. Switch only between complete six-lineup groups.
            shared = (b['slot_ids'] // 6 % 2 == 1) & (b['public'][:, 3] == 0)
            played = np.where(shared, fixed_bid(b), picks) if shared.any() else picks
            parts.append(played)
            traces.append((b['slot_ids'], b['seats'], lengths, scores, beta.cpu().numpy(), picks, played))
        picks = np.concatenate(parts)
        pool.step_batches(np.concatenate([b['slot_ids'] for b in batches]),
                          np.concatenate([b['seats'] for b in batches]), picks, np.zeros(len(picks), np.float32))
    raw = pool.build_train_batch(True, 16, True)
    if raw['num_liveness_faults'] or raw['num_episodes'] != tables:
        raise RuntimeError('Incomplete teacher games')
    logits, belief, raw['picks'] = align(raw, traces)
    if not np.isfinite(logits).all() or not np.isfinite(belief).all():
        raise FloatingPointError('Nonfinite teacher outputs')
    raw['logits'] = logits
    raw['beta'] = belief
    return raw


def minibatches(raw, batch_size, rng, device):
    """Shuffle decisions, omitting forced moves but keeping them in the history."""
    lengths = np.diff(raw['offsets'])
    indices = rng.permutation(np.flatnonzero(lengths > 1))
    support = value_support()
    bins = np.searchsorted(support, raw['targets'])
    if not np.array_equal(support[bins], raw['targets']):
        raise ValueError('Invalid score')
    lengths_h = raw['mask'].sum(1)
    pos = 0
    for n in balanced_minibatches(len(indices), batch_size):
        rows = indices[pos:pos+n]
        pos += n
        sizes = lengths[rows]
        offsets = np.r_[np.int32(0), sizes.cumsum(dtype=np.int32)]
        actions = np.arange(offsets[-1]) + np.repeat(raw['offsets'][rows] - offsets[:-1], sizes)
        end = max(1, lengths_h[rows].max())

        def tensor(a):
            return torch.from_numpy(a).to(device, non_blocking=True)

        obs = ActorBatch(tensor(raw['cards'][rows]), tensor(raw['public'][rows]),
                         tensor(raw['hist'][rows, :end]), tensor(raw['mask'][rows, :end]))
        legal = CSR(tensor(raw['legal_rec'][actions]), tensor(offsets))
        owner = segment_owner(legal.offsets, total_actions=len(actions))
        picks = tensor((offsets[:-1] + raw['picks'][rows]).astype(np.int64))
        probs = segment_log_softmax(tensor(raw['logits'][actions]), legal.offsets, owner).exp() * .5
        probs[picks] += .5
        counts = tensor(raw['belief_targets'][rows]).float()
        mask = counts.sum(1, keepdim=True) > 0
        prior = tensor(raw['beta'][rows]).masked_fill(~mask, -1.e4).softmax(-1)
        belief = .5 * (counts + prior * counts.sum(2, keepdim=True))
        yield Targets(obs, legal, owner, probs, picks, tensor(raw['private'][rows]), belief, tensor(bins[rows]))


def losses(model, batch):
    h = model.encode(batch.obs)
    logits = model.logits(h, batch.obs, batch.legal, batch.owner)
    logp = segment_log_softmax(logits, batch.legal.offsets, batch.owner)
    pi = -(batch.probs * logp).sum() / len(batch.picks)
    belief = _compute_belief_loss(model.belief(h), batch.belief)
    value, _ = model.value(h, batch.private)
    return pi, belief, F.nll_loss(value, batch.returns), logits


class Student:
    def __init__(self, arch, device, lr):
        self.model = Model(load_arch_config(arch)).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1.e-4,
                                           fused=device.type == 'cuda')
        self.steps = 0
        self.rows = 0

    def update(self, batch, lr, search=None):
        self.optimizer.param_groups[0]['lr'] = lr
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=batch.picks.is_cuda):
            pi, belief, value, _ = losses(self.model, batch)
            loss = pi + .2 * belief + .2 * value
            if search is not None:
                obs, legal, moves = search
                logits = self.model.logits(self.model.encode(obs), obs, legal)
                lp = segment_log_softmax(logits, legal.offsets)
                loss = loss - lp[moves].mean(1).sum() / len(batch.picks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.steps += 1
        self.rows += len(batch.picks)
        return torch.stack([pi, belief, value]).detach()
