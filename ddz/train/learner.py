from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ddz.env.rules import score_to_bin
from ddz.env.types import ActorBatch, CSR
from ddz.nn.export import PolicyOnly
from ddz.nn.model import Model
from ddz.obs.csr import segment_entropy, segment_log_softmax
from ddz.train.collector import TrainBatch


@dataclass
class LearnerConfig:
    score_scale: float = 16.0
    entropy_coef: float = 0.01
    value_loss_coef: float = 0.5
    belief_loss_coef: float = 0.10
    clip_eps: float = 0.15
    kl_stop: float = 0.02
    adv_clip: float = 6.0
    adv_rms_ema: float = 0.99
    ppo_epochs: int = 2
    minibatch_states: int = 512
    microbatch_max_states: int = 512
    microbatch_max_actions: int = 32768
    lr: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    use_bf16: bool = True


@dataclass
class TrainStats:
    loss_total: float
    loss_pi: float
    loss_v: float
    loss_b: float
    entropy: float
    approx_kl: float
    ppo_clip_frac: float
    adv_clip_frac: float
    adv_rms: float
    raw_adv_std: float
    grad_norm_pre: float
    grad_clip_rate: float
    opt_steps: int
    kl_early_stopped: bool
    old_v_s: float
    update_s: float


def _build_adamw_param_groups(model: Model, weight_decay: float) -> list[dict]:
    """SPEC Section 1.3: apply weight decay ONLY to 2D+ matrix weights (not biases or LayerNorm)."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "ln" not in name and "norm" not in name:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def _slice_csr_fast(
    legal_rec: torch.Tensor,
    offsets_np: np.ndarray,
    idx_np: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized CSR row slice by arbitrary integer index array idx_np[B]."""
    starts = offsets_np[idx_np]
    ends = offsets_np[idx_np + 1]
    lens = ends - starts
    B = idx_np.shape[0]
    new_off = np.empty(B + 1, dtype=np.int32)
    new_off[0] = 0
    np.cumsum(lens, out=new_off[1:])
    total_a = int(new_off[B])

    # Build flat index map via pure numpy repeat + arange offset
    # flat_idx[k] = starts[row(k)] + (k - new_off[row(k)])
    row_rep = np.repeat(np.arange(B, dtype=np.int64), lens)
    flat_idx = np.arange(total_a, dtype=np.int64) - new_off[row_rep] + starts[row_rep]
    rec_slice = legal_rec[torch.from_numpy(flat_idx)]
    return rec_slice, torch.from_numpy(new_off)


def _compute_belief_loss(
    beta_logits: torch.Tensor,
    belief_targets: torch.Tensor,
) -> torch.Tensor:
    """SPEC Section 1.3 Eq. (70): capacity-masked cross-entropy over unknown post-lower-bound counts.

    beta_logits: float32 [B, 15, 3]
    belief_targets: uint8 [B, 15, 3]
    """
    bt = belief_targets.float()          # [B, 15, 3]
    cap = bt.sum(dim=1)                  # [B, 3]: remaining capacity C_h per container
    valid_h = cap > 0.0                  # [B, 3]
    N = cap.sum(dim=1)                   # [B]: total unknown count after hard lower bounds
    active = N > 0.0                     # [B]

    B = beta_logits.shape[0]
    if not active.any():
        return beta_logits.sum() * 0.0

    beta_act = beta_logits[active].float()           # [B_a, 15, 3]
    bt_act = bt[active]                              # [B_a, 15, 3]
    vh_act = valid_h[active].unsqueeze(1)            # [B_a, 1, 3]
    N_act = N[active]                                # [B_a]

    masked_beta = beta_act.masked_fill(~vh_act, float("-inf"))
    log_p = F.log_softmax(masked_beta, dim=-1)
    safe_log_p = torch.where(vh_act, log_p, torch.zeros_like(log_p))
    row_loss = -(bt_act * safe_log_p).sum(dim=(1, 2)) / N_act.clamp_min(1.0)
    # Average equally over ALL B rows in batch (N==0 rows contribute 0 per SPEC Section 1.3)
    return row_loss.sum() / float(B)


class Learner:
    """SPEC v1.2 centralized-critic MC-PPO learner with 85-bin CE & outlier advantage guard."""

    def __init__(
        self,
        model: Model,
        cfg: LearnerConfig,
        device: torch.device | str = "cuda",
        seed: int = 2026,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.cfg = cfg
        self.use_bf16 = bool(
            cfg.use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.optimizer = torch.optim.AdamW(
            _build_adamw_param_groups(self.model, cfg.weight_decay),
            lr=cfg.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        self.adv_rms: float = 1.0
        self._rng = np.random.default_rng(seed)
        self._backbone_frozen: bool = False

    def set_backbone_frozen(self, frozen: bool) -> None:
        """For Stage 1 -> Stage 2 transfer (SPEC Section 7: freeze trunk/play/history first 10 gens)."""
        if frozen == self._backbone_frozen:
            return
        for mod in (self.model.history, self.model.trunk, self.model.play_head):
            for p in mod.parameters():
                p.requires_grad_(not frozen)
        self._backbone_frozen = frozen

    def _make_microbatch(
        self,
        batch: TrainBatch,
        offsets_np: np.ndarray,
        idx_np: np.ndarray,
        trim_hist: bool = True,
    ) -> Tuple[ActorBatch, CSR, torch.Tensor, torch.Tensor]:
        idx_t = torch.from_numpy(idx_np)
        cards = batch.cards[idx_t]
        pub = batch.public[idx_t]
        hist = batch.hist[idx_t]
        mask = batch.mask[idx_t]
        priv = batch.private[idx_t]
        bt = batch.belief_targets[idx_t]

        if trim_hist and self.model.cfg.uses_gru and hist.shape[1] > 1:
            max_h = max(1, int(mask.sum(dim=1).max().item()))
            if max_h < hist.shape[1]:
                hist = hist[:, :max_h].contiguous()
                mask = mask[:, :max_h].contiguous()

        rec, off = _slice_csr_fast(batch.legal_rec, offsets_np, idx_np)
        obs = ActorBatch(
            cards=cards.to(self.device, non_blocking=True),
            public=pub.to(self.device, non_blocking=True),
            hist=hist.to(self.device, non_blocking=True),
            mask=mask.to(self.device, non_blocking=True),
        )
        csr = CSR(
            rec=rec.to(self.device, non_blocking=True),
            offsets=off.to(self.device, non_blocking=True),
        )
        return obs, csr, priv.to(self.device, non_blocking=True), bt.to(self.device, non_blocking=True)

    @torch.inference_mode()
    def compute_old_v(self, batch: TrainBatch) -> torch.Tensor:
        """Compute frozen baseline V_{phi_0}(x_t) over entire generation before PPO epochs."""
        self.model.eval()
        N = batch.num_rows
        old_v = torch.empty((N,), dtype=torch.float32)
        offsets_np = batch.offsets.numpy()

        pos = 0
        while pos < N:
            end = min(N, pos + self.cfg.microbatch_max_states)
            idx_np = np.arange(pos, end, dtype=np.int64)
            idx_t = torch.from_numpy(idx_np)
            hist = batch.hist[idx_t]
            mask = batch.mask[idx_t]
            if self.model.cfg.uses_gru and hist.shape[1] > 1:
                max_h = max(1, int(mask.sum(dim=1).max().item()))
                hist = hist[:, :max_h].contiguous()
                mask = mask[:, :max_h].contiguous()

            obs = ActorBatch(
                cards=batch.cards[idx_t].to(self.device, non_blocking=True),
                public=batch.public[idx_t].to(self.device, non_blocking=True),
                hist=hist.to(self.device, non_blocking=True),
                mask=mask.to(self.device, non_blocking=True),
            )
            priv = batch.private[idx_t].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                h = self.model.encode(obs)
                _, v_exp = self.model.value(h, priv, score_scale=self.cfg.score_scale)
            old_v[pos:end] = v_exp.cpu()
            pos = end
        return old_v

    def update(self, batch: TrainBatch) -> TrainStats:
        N = batch.num_rows
        if N == 0:
            raise ValueError("Cannot update on empty TrainBatch")

        # 1. Frozen V_{phi_0}
        t0 = time.perf_counter()
        old_v = self.compute_old_v(batch)
        t1 = time.perf_counter()
        old_v_s = t1 - t0

        # 2. Target bins (85-class exact integer score) & guarded Actor advantages
        targets_np = batch.targets.numpy()
        target_bins = torch.tensor(
            [score_to_bin(int(v)) for v in targets_np], dtype=torch.int64
        )
        raw_adv = batch.targets.float() / float(self.cfg.score_scale) - old_v
        raw_adv_std = float(raw_adv.std(unbiased=False).item())
        batch_rms = float(torch.sqrt((raw_adv * raw_adv).mean()).item())
        self.adv_rms = self.cfg.adv_rms_ema * self.adv_rms + (1.0 - self.cfg.adv_rms_ema) * batch_rms
        denom = max(1.0, self.adv_rms)
        norm_adv = raw_adv / denom

        if math.isfinite(self.cfg.adv_clip):
            adv_clip_frac = float((norm_adv.abs() > self.cfg.adv_clip).float().mean().item())
            adv_all = norm_adv.clamp(-self.cfg.adv_clip, self.cfg.adv_clip)
        else:
            adv_clip_frac = 0.0
            adv_all = norm_adv

        # 3. 2 PPO epochs, logical minibatch 512, microbatch <=512 states & <=32,768 actions
        self.model.train()
        offsets_np = batch.offsets.numpy()
        row_lens = offsets_np[1:] - offsets_np[:-1]

        tot_loss = 0.0
        tot_pi = 0.0
        tot_v = 0.0
        tot_b = 0.0
        tot_ent = 0.0
        tot_kl = 0.0
        tot_clip = 0.0
        tot_grad_norm = 0.0
        grad_clipped = 0
        opt_steps = 0
        kl_stopped = False

        for _epoch in range(self.cfg.ppo_epochs):
            perm = self._rng.permutation(N)
            mb_start = 0
            while mb_start < N:
                mb_end = min(N, mb_start + self.cfg.minibatch_states)
                mb_idx = perm[mb_start:mb_end]
                mb_B = int(mb_idx.shape[0])
                mb_start = mb_end

                self.optimizer.zero_grad(set_to_none=True)

                mb_loss_acc = 0.0
                mb_pi_acc = 0.0
                mb_v_acc = 0.0
                mb_b_acc = 0.0
                mb_ent_acc = 0.0
                mb_kl_acc = 0.0
                mb_clip_acc = 0.0

                # Split logical minibatch into GPU microbatches along state boundaries
                sub_pos = 0
                while sub_pos < mb_B:
                    sub_end = sub_pos + 1
                    act_cnt = int(row_lens[mb_idx[sub_pos]])
                    while sub_end < mb_B and (sub_end - sub_pos) < self.cfg.microbatch_max_states:
                        nxt_a = int(row_lens[mb_idx[sub_end]])
                        if act_cnt + nxt_a > self.cfg.microbatch_max_actions:
                            break
                        act_cnt += nxt_a
                        sub_end += 1

                    sub_idx = mb_idx[sub_pos:sub_end]
                    sub_B = int(sub_idx.shape[0])
                    sub_pos = sub_end
                    weight = float(sub_B) / float(mb_B)

                    obs_mb, csr_mb, priv_mb, bt_mb = self._make_microbatch(
                        batch, offsets_np, sub_idx, trim_hist=True
                    )
                    sub_idx_t = torch.from_numpy(sub_idx)
                    pick_mb = batch.picks[sub_idx_t].to(self.device, non_blocking=True).long()
                    old_lp_mb = batch.old_logp[sub_idx_t].to(self.device, non_blocking=True)
                    adv_mb = adv_all[sub_idx_t].to(self.device, non_blocking=True)
                    tbin_mb = target_bins[sub_idx_t].to(self.device, non_blocking=True)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                        h = self.model.encode(obs_mb)
                        logits = self.model.logits(h, obs_mb, csr_mb)
                        beta = self.model.belief(h)
                        v_logp, _ = self.model.value(h, priv_mb, score_scale=self.cfg.score_scale)

                    # All PPO math, log-softmax, ratios, and losses strictly in FP32
                    log_probs = segment_log_softmax(logits.float(), csr_mb.offsets)
                    new_lp = log_probs[csr_mb.offsets[:-1].long() + pick_mb]
                    log_ratio = (new_lp - old_lp_mb).clamp(-20.0, 20.0)
                    ratio = torch.exp(log_ratio)

                    surr1 = ratio * adv_mb
                    surr2 = ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_mb
                    l_pi = -torch.minimum(surr1, surr2).mean()
                    l_v = F.nll_loss(v_logp.float(), tbin_mb)
                    l_b = _compute_belief_loss(beta.float(), bt_mb)
                    ent = segment_entropy(log_probs, csr_mb.offsets).mean()

                    loss = (
                        l_pi
                        + self.cfg.value_loss_coef * l_v
                        + self.cfg.belief_loss_coef * l_b
                        - self.cfg.entropy_coef * ent
                    )
                    (loss * weight).backward()

                    with torch.no_grad():
                        # Non-negative KL estimator (SPEC Section 4.2): mean(exp(lr) - 1 - lr)
                        kl_val = float((ratio - 1.0 - log_ratio).mean().item())
                        clip_val = float(((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean().item())
                        mb_loss_acc += float(loss.item()) * weight
                        mb_pi_acc += float(l_pi.item()) * weight
                        mb_v_acc += float(l_v.item()) * weight
                        mb_b_acc += float(l_b.item()) * weight
                        mb_ent_acc += float(ent.item()) * weight
                        mb_kl_acc += kl_val * weight
                        mb_clip_acc += clip_val * weight

                # Global grad norm clip across all heads
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.cfg.grad_clip_norm,
                    ).item()
                )
                self.optimizer.step()
                opt_steps += 1

                tot_loss += mb_loss_acc
                tot_pi += mb_pi_acc
                tot_v += mb_v_acc
                tot_b += mb_b_acc
                tot_ent += mb_ent_acc
                tot_kl += mb_kl_acc
                tot_clip += mb_clip_acc
                tot_grad_norm += grad_norm
                if grad_norm > self.cfg.grad_clip_norm:
                    grad_clipped += 1

                if mb_kl_acc > self.cfg.kl_stop:
                    kl_stopped = True
                    break

            if kl_stopped:
                break

        update_s = time.perf_counter() - t1
        inv = 1.0 / max(1, opt_steps)
        return TrainStats(
            loss_total=tot_loss * inv,
            loss_pi=tot_pi * inv,
            loss_v=tot_v * inv,
            loss_b=tot_b * inv,
            entropy=tot_ent * inv,
            approx_kl=tot_kl * inv,
            ppo_clip_frac=tot_clip * inv,
            adv_clip_frac=adv_clip_frac,
            adv_rms=self.adv_rms,
            raw_adv_std=raw_adv_std,
            grad_norm_pre=tot_grad_norm * inv,
            grad_clip_rate=float(grad_clipped) * inv,
            opt_steps=opt_steps,
            kl_early_stopped=kl_stopped,
            old_v_s=old_v_s,
            update_s=update_s,
        )

    def publish(self) -> PolicyOnly:
        """Export current Critic-free PolicyOnly snapshot on target device."""
        pol = self.model.export_policy().to(self.device)
        pol.eval()
        return pol
