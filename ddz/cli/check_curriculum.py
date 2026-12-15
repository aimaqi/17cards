"""Score several P2 checkpoints on identical, fresh development states without updates."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.env.rules import load_rule_spec
from ddz.env.types import ActorBatch, CSR
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.nn.model import Model, load_arch_config
from ddz.obs.csr import segment_log_softmax, segment_owner
from ddz.train.arena import DEV_BASE
from ddz.train.checkpoint import load_checkpoint
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan, play_groups, teacher_targets
from ddz.train.learner import Learner, LearnerConfig


@torch.inference_mode()
def predict(learner, batch, labels):
    """One greedy action, teacher NLL and reference-return error per state."""
    result = []
    device = learner.device
    offsets = batch.offsets.numpy()
    first = 0
    while first < batch.num_rows:
        a = offsets[first]
        end = min(first + 1024, batch.num_rows,
                  max(first + 1, int(offsets.searchsorted(a + 32768, side="right")) - 1))
        rows = slice(first, end)
        rec = batch.legal_rec[a:offsets[end]].to(device)
        off = (batch.offsets[first:end+1] - int(a)).to(device)
        owner = segment_owner(off, total_actions=len(rec))
        obs = ActorBatch(*(getattr(batch, k)[rows].to(device) for k in ("cards", "public", "hist", "mask")))
        h = learner.model.encode(obs)
        logits = learner.model.logits(h, obs, CSR(rec, off), owner)
        lp = segment_log_softmax(logits, off, owner)
        targets = off[:-1].long() + labels.picks[rows].to(device)
        values, estimate = learner.value(h, batch.private[rows].to(device), obs.public)
        actual = batch.targets[rows].to(device)
        bins = torch.searchsorted(learner._support_i64, actual)
        index = torch.arange(end - first, device=device)
        scores = logits.cpu().numpy()
        starts = offsets[first:end] - a
        maximum = np.maximum.reduceat(scores, starts)
        mask = scores == np.repeat(maximum, np.diff(offsets[first:end+1]))
        best = np.minimum.reduceat(np.where(mask, np.arange(len(scores)), len(scores)), starts)
        selected = batch.legal_rec[best+a]
        teacher = batch.legal_rec[labels.picks[rows] + batch.offsets[rows].long()]
        result.append(np.column_stack((
            best-starts, -lp[targets].cpu().numpy(), selected[:, 18].numpy(), teacher[:, 18].numpy(),
            (estimate*learner.cfg.score_scale - actual).cpu().numpy(), -values[index, bins].cpu().numpy(),
        )))
        first = end
    out = np.concatenate(result)
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite diagnostic prediction")
    return out


def summarize(predictions, public, lens, labels):
    picks, ce, size, teacher_size, error, nll = np.concatenate(predictions).T
    pub = np.concatenate(public)
    can_play, opening, partner = play_groups(pub, np.concatenate(lens))
    truth = np.concatenate(labels)
    high = (pub[:, 3] == 1) & (pub[:, 35:38].sum(1) >= 2)
    behavior = {}
    for name, group in {
        "play": can_play, "opening": opening, "partner": partner,
        "partner_down": partner & (pub[:, 17] == 1), "partner_up": partner & (pub[:, 16] == 1),
        "other_play": can_play & ~opening & ~partner, "high_play": high & can_play,
    }.items():
        if group.any():
            behavior[name] = dict(
                rows=int(group.sum()), match=float((picks[group] == truth[group]).mean()),
                teacher_nll=float(ce[group].mean()), cards=float(size[group].mean()),
                teacher_cards=float(teacher_size[group].mean()), pass_rate=float((size[group] == 0).mean()),
                teacher_pass_rate=float((teacher_size[group] == 0).mean()))
    value = {}
    for name, group in {"all": np.ones(len(pub), bool), "high_play": high,
                        "other_play": (pub[:, 3] == 1) & ~high}.items():
        if group.any():
            value[name] = dict(rows=int(group.sum()), nll=float(nll[group].mean()),
                               rmse=float(np.sqrt(np.mean(error[group]**2))), bias=float(error[group].mean()))
    return dict(behavior=behavior, value=value)


def evaluate(args, teacher):
    if min(args.episodes, args.batch, args.threads) < 1 or args.offset < 0 or args.offset + args.episodes > 2**62:
        raise ValueError("Invalid development sample range or batch size")
    rule = load_rule_spec(args.rule)
    arch = load_arch_config(args.arch)
    models, reports = [], []
    for path in [args.reference, *args.candidate]:
        learner = Learner(Model(arch), LearnerConfig(use_bf16=False, score_scale=rule.score_scale), args.device)
        with path.open("rb") as f:
            fingerprint = file_digest(f, "sha256").hexdigest()
            f.seek(0)
            ckpt = load_checkpoint(f, learner, rule_id=args.rule, load_optimizer=False)
        learner.model.eval()
        models.append(learner)
        reports.append(dict(path=str(path), sha256=fingerprint, generation=ckpt["generation"],
                            plan=asdict(learner.plan) if learner.plan else None))
        del ckpt
    policy = models[0].publish()
    slots = (args.batch + args.threads - 1) // args.threads
    collector = Collector(args.threads, slots, False, args.device, use_bf16=False, seed=args.seed)
    torch.set_float32_matmul_precision("highest")
    public, lens, labels = [], [], []
    results = [[] for _ in models]
    for first in range(0, args.episodes, args.batch):
        specs = [_ddz_cpp.EpisodeSpec(i, DEV_BASE + args.offset + i, args.rule, [0, 0, 0])
                 for i in range(first, min(first+args.batch, args.episodes))]
        batch, _ = collector.collect(specs, {0: policy}, full_history=arch.uses_gru,
                                     redeal_zero_bootstrap=rule.redeal_target == "zero_bootstrap")
        # Same frozen behavior, same complete set of labels and same returns for all candidates.
        plan = TrainingPlan(0, 1., 1., 0, 1., 1., teacher_coef=1., teacher_rows=batch.num_rows)
        targets = teacher_targets(batch, teacher, plan, 1)
        public.append(batch.public.numpy())
        lens.append(np.diff(batch.offsets.numpy()))
        labels.append(targets.picks.numpy())
        for model, predictions in zip(models, results, strict=True):
            predictions.append(predict(model, batch, targets))
    for row, predictions in zip(reports, results, strict=True):
        row.update(summarize(predictions, public, lens, labels))
    return dict(rule=asdict(rule), episodes=args.episodes, first_seed=DEV_BASE+args.offset,
                behavior="sampled_reference_self_play", teacher=teacher.meta, sample_seed=args.seed,
                device=args.device, precision="fp32", batch=args.batch, threads=args.threads,
                engine_sha256=digest(Path(_ddz_cpp.__file__)), torch_version=str(torch.__version__),
                checkpoints=reports)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path, help="Frozen training checkpoint controlling every seat")
    p.add_argument("--candidate", required=True, nargs="+", type=Path, help="Training checkpoints to compare")
    p.add_argument("--arch", default="large_v1")
    p.add_argument("--rule", choices=("classic_rob_v1", "dz_fixed_v1"), default="classic_rob_v1")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--episodes", type=int, default=2048)
    p.add_argument("--offset", type=int, default=50_000_000)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    if args.out.exists():
        raise FileExistsError(args.out)
    data = evaluate(args, DouZero("douzero-adp", torch.device(args.device)))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    for row in data["checkpoints"]:
        print(row["path"], {k: round(s["match"], 4) for k, s in row["behavior"].items()}, row["value"])


if __name__ == "__main__":
    main()
