from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ddz.env.rules import value_support
from ddz.env.types import ActorBatch, CSR
from ddz.nn.export import PolicyOnly
from ddz.nn.model import Model
from ddz.nn.joint import JointModel
from ddz.obs.csr import segment_entropy, segment_log_softmax
from ddz.train.collector import TrainBatch
from ddz.train.landlord_focus import anchor_penalty, focus_weights
from ddz.train.curriculum import TrainingPlan, allowed_scores, teacher_targets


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
    use_compile: bool = False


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
    updated_rows: int
    completed_epochs: int
    minibatch_sizes: list[int]
    minibatch_kl: list[float]
    minibatch_grad_norm: list[float]
    kl_early_stopped: bool
    old_v_s: float
    update_s: float
    loss_teacher: float
    teacher_counts: dict[str, int]
    teacher_s: float
    high_rows: int
    high_value_rmse: float | None
    high_adv_clip_frac: float | None
    loss_anchor: float


def balanced_minibatches(rows: int, limit: int) -> list[int]:
    """Cover every shuffled row with ceil(rows/limit) nearly equal logical steps."""
    if rows <= 0 or limit <= 0:
        raise ValueError("rows and minibatch_states must be positive")
    count = (rows + limit - 1) // limit
    size, extra = divmod(rows, count)
    return [size + 1] * extra + [size] * (count - extra)


def _build_adamw_param_groups(model: Model | JointModel, weight_decay: float) -> list[dict]:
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


def _slice_csr_gpu(
    legal_rec_g: torch.Tensor,
    offsets_g: torch.Tensor,
    sub_idx_g: torch.Tensor,
    total_a: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU CSR row slice returning (rec_slice[total_a, 19], new_off[B+1], owner[total_a]).

    Passing CPU-known `total_a` into repeat_interleave(..., output_size=total_a) avoids any
    hidden CUDA stream synchronization.
    """
    device = legal_rec_g.device
    sub_B = int(sub_idx_g.shape[0])
    starts = offsets_g[sub_idx_g]
    ends = offsets_g[sub_idx_g + 1]
    lens = ends - starts

    new_off_i64 = torch.empty(sub_B + 1, device=device, dtype=torch.int64)
    new_off_i64[0] = 0
    torch.cumsum(lens, dim=0, out=new_off_i64[1:])

    owner = torch.repeat_interleave(
        torch.arange(sub_B, device=device, dtype=torch.int64),
        lens,
        output_size=total_a,
    )
    flat_idx = (
        torch.arange(total_a, device=device, dtype=torch.int64)
        - new_off_i64[owner]
        + starts[owner]
    )
    return legal_rec_g[flat_idx], new_off_i64.to(torch.int32), owner


def _compute_belief_loss(
    beta_logits: torch.Tensor,
    belief_targets: torch.Tensor,
) -> torch.Tensor:
    """SPEC Section 1.3 Eq. (70): capacity-masked cross-entropy over unknown post-lower-bound counts.

    Branch-free and zero-GPU-sync (torch.compile safe). Rows with N==0 and containers with cap==0
    contribute strictly zero loss and strictly zero gradient.
    """
    bt = belief_targets.float()               # [B, 15, 3]
    cap = bt.sum(dim=1)                       # [B, 3]: remaining capacity C_h per container
    valid_h = (cap > 0.0).unsqueeze(1)        # [B, 1, 3]
    N = cap.sum(dim=1)                        # [B]: total unknown count after hard lower bounds
    active = N > 0.0                          # [B]

    # Keep all 3 logits unmasked on inactive (N==0) rows so log_softmax stays finite;
    # safe_log_p masks them strictly to 0, guaranteeing zero loss & zero gradient.
    row_has_valid = valid_h | (~active).view(-1, 1, 1)
    masked_beta = beta_logits.float().masked_fill(~row_has_valid, float("-inf"))
    log_p = F.log_softmax(masked_beta, dim=-1)
    safe_log_p = torch.where(valid_h, log_p, torch.zeros_like(log_p))
    row_loss = -(bt * safe_log_p).sum(dim=(1, 2)) / N.clamp_min(1.0)
    row_loss = torch.where(active, row_loss, torch.zeros_like(row_loss))
    return row_loss.mean()


class Learner:
    """SPEC v1.2 centralized-critic MC-PPO learner with GPU-resident batching & torch.compile."""

    def __init__(
        self,
        model: Model | JointModel,
        cfg: LearnerConfig,
        device: torch.device | str = "cuda",
        seed: int = 2026,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        self.model = model.to(self.device)
        self.cfg = cfg
        self.plan: TrainingPlan | None = None
        self.use_bf16 = bool(
            cfg.use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.use_compile = bool(
            cfg.use_compile
            and self.device.type == "cuda"
            and not os.environ.get("DDZ_NO_COMPILE")
        )

        # Fused AdamW collapses ~60 parameter update kernels into a single multi-tensor CUDA kernel
        adamw_kwargs: dict = dict(lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8)
        if self.device.type == "cuda":
            adamw_kwargs["fused"] = True
        self.optimizer = torch.optim.AdamW(
            _build_adamw_param_groups(self.model, cfg.weight_decay),
            **adamw_kwargs,
        )
        self._support_i64 = torch.from_numpy(value_support()).to(self.device)
        self.adv_rms: float = 1.0
        self._rng = np.random.default_rng(seed)
        self.landlord_reference = None
        self._backbone_frozen: bool = False
        self._trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        self._old_v_fn = self._old_v_step_eager
        self._fwd_loss_fn = self._fwd_loss_step_eager
        if self.use_compile:
            self._old_v_fn = torch.compile(self._old_v_step_eager, dynamic=True)
            self._fwd_loss_fn = torch.compile(self._fwd_loss_step_eager, dynamic=True)

    def configure_plan(self, plan: TrainingPlan) -> None:
        self.plan = plan
        self.cfg.lr = plan.lr
        self.cfg.kl_stop = plan.kl_stop
        self.cfg.adv_clip = plan.adv_clip

    def value(self, h, priv, pub):
        lp, v = self.model.value(h, priv, score_scale=self.cfg.score_scale)
        if self.plan and self.plan.mask_value:
            possible = allowed_scores(pub, self._support_i64)
            lp = F.log_softmax(lp.float().masked_fill(~possible, -torch.inf), dim=-1)
            v = (lp.exp() * self._support_i64.float()).sum(1) / self.cfg.score_scale
        return lp, v

    def set_backbone_frozen(self, frozen: bool) -> None:
        """For Stage 1 -> Stage 2 transfer (SPEC Section 7: freeze trunk/play/history first 10 gens)."""
        if frozen == self._backbone_frozen:
            return
        for mod in (self.model.history, self.model.trunk, self.model.play_head):
            for p in mod.parameters():
                p.requires_grad_(not frozen)
        self._backbone_frozen = frozen
        self._trainable_params = [p for p in self.model.parameters() if p.requires_grad]

    def _old_v_step_eager(
        self,
        cards: torch.Tensor,
        pub: torch.Tensor,
        hist: torch.Tensor,
        mask: torch.Tensor,
        priv: torch.Tensor,
    ) -> torch.Tensor:
        obs = ActorBatch(cards=cards, public=pub, hist=hist, mask=mask)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            h = self.model.encode(obs)
            _, v_exp = self.value(h, priv, pub)
        return v_exp

    def _fwd_loss_step_eager(
        self,
        cards: torch.Tensor,
        pub: torch.Tensor,
        hist: torch.Tensor,
        mask: torch.Tensor,
        rec: torch.Tensor,
        off: torch.Tensor,
        owner: torch.Tensor,
        priv: torch.Tensor,
        bt: torch.Tensor,
        picks: torch.Tensor,
        old_lp: torch.Tensor,
        adv: torch.Tensor,
        tbin: torch.Tensor,
        value_weights: torch.Tensor | None,
        teacher_picks: torch.Tensor | None,
        teacher_weights: torch.Tensor | None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        obs = ActorBatch(cards=cards, public=pub, hist=hist, mask=mask)
        csr = CSR(rec=rec, offsets=off)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            h = self.model.encode(obs)
            logits = self.model.logits(h, obs, csr, owner=owner)
            if self.landlord_reference is not None:
                # The shared encoder is frozen. These rows contain only landlord PLAY.
                with torch.no_grad():
                    ref_logits = self.landlord_reference._play(h, obs, csr, owner)
            beta = self.model.belief(h)
            v_logp, _ = self.value(h, priv, pub)

        # All PPO math, log-softmax, ratios, and losses strictly in FP32
        log_probs = segment_log_softmax(logits.float(), off, owner=owner)
        new_lp = log_probs[off[:-1].long() + picks]
        log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)

        surr1 = ratio * adv
        surr2 = ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv
        l_pi = -torch.minimum(surr1, surr2).mean()
        if value_weights is None:
            l_v = F.nll_loss(v_logp.float(), tbin)
        else:
            l_v = (F.nll_loss(v_logp.float(), tbin, reduction="none") * value_weights).mean()
        l_b = _compute_belief_loss(beta.float(), bt)
        ent = segment_entropy(log_probs, off, owner=owner).mean()

        loss = (
            l_pi
            + self.cfg.value_loss_coef * l_v
            + self.cfg.belief_loss_coef * l_b
            - self.cfg.entropy_coef * ent
        )
        l_anchor = loss.new_zeros(())
        if self.landlord_reference is not None:
            ref_lp = segment_log_softmax(ref_logits.float(), off, owner=owner)
            l_anchor = anchor_penalty(pub, owner, ref_lp, log_probs)
            loss = loss + l_anchor
        l_teacher = loss.new_zeros(())
        if teacher_picks is not None:
            teacher_lp = log_probs[off[:-1].long() + teacher_picks]
            l_teacher = -(teacher_lp * teacher_weights).mean()
            loss = loss + self.plan.teacher_coef * l_teacher
        kl = (ratio - 1.0 - log_ratio).mean().detach()
        clip_f = ((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean().detach()
        return loss, l_pi.detach(), l_v.detach(), l_b.detach(), ent.detach(), kl, clip_f, l_teacher.detach(), l_anchor.detach()

    @torch.inference_mode()
    def _compute_old_v_gpu(
        self,
        cards_g: torch.Tensor,
        pub_g: torch.Tensor,
        hist_g: torch.Tensor,
        mask_g: torch.Tensor,
        priv_g: torch.Tensor,
        row_hist_len_np: np.ndarray,
    ) -> torch.Tensor:
        """Compute frozen baseline V_{phi_0}(x_t) directly in GPU VRAM before PPO epochs."""
        self.model.eval()
        N = int(cards_g.shape[0])
        old_v = torch.empty((N,), device=self.device, dtype=torch.float32)
        chunk = max(1024, self.cfg.microbatch_max_states)
        uses_gru = self.model.cfg.uses_gru
        H_full = int(hist_g.shape[1])

        pos = 0
        while pos < N:
            end = min(N, pos + chunk)
            if uses_gru and H_full > 1:
                max_h = max(1, int(row_hist_len_np[pos:end].max()))
                pad_h = min(H_full, ((max_h + 31) // 32) * 32)
                h_sl = hist_g[pos:end, :pad_h]
                m_sl = mask_g[pos:end, :pad_h]
            else:
                h_sl = hist_g[pos:end]
                m_sl = mask_g[pos:end]
            old_v[pos:end] = self._old_v_fn(
                cards_g[pos:end], pub_g[pos:end], h_sl, m_sl, priv_g[pos:end]
            )
            pos = end
        return old_v

    @torch.inference_mode()
    def compute_old_v(self, batch: TrainBatch) -> torch.Tensor:
        """Compatibility helper returning CPU FP32 old_v[N] for direct callers/tests."""
        row_hist_len_np = batch.mask.sum(dim=1).numpy()
        old_v_g = self._compute_old_v_gpu(
            batch.cards.to(self.device, non_blocking=True),
            batch.public.to(self.device, non_blocking=True),
            batch.hist.to(self.device, non_blocking=True),
            batch.mask.to(self.device, non_blocking=True),
            batch.private.to(self.device, non_blocking=True),
            row_hist_len_np,
        )
        return old_v_g.cpu()

    def update(self, batch: TrainBatch, *, generation: int | None = None, teacher=None) -> TrainStats:
        if batch.num_liveness_faults:
            raise ValueError("Cannot update a batch containing liveness faults")
        N = batch.num_rows
        if N == 0:
            raise ValueError("Cannot update on empty TrainBatch")

        labels = None
        teacher_s = 0.
        if self.plan:
            if generation is None:
                raise ValueError("Training plan requires the absolute generation")
            if self.plan.teacher_coef:
                if teacher is None or self._backbone_frozen:
                    raise ValueError("Distillation needs a teacher and a trainable play policy")
                started = time.perf_counter()
                labels = teacher_targets(batch, teacher, self.plan, generation)
                teacher_s = time.perf_counter() - started
            for group in self.optimizer.param_groups:
                group["lr"] = self.plan.rate(generation)
        t0 = time.perf_counter()

        # Keep lightweight integer metadata on CPU for zero-sync microbatch sizing & hist trimming
        offsets_np = batch.offsets.numpy()
        row_lens_np = offsets_np[1:] - offsets_np[:-1]
        row_hist_len_np = batch.mask.sum(dim=1).numpy()

        # Upload entire generation (~15-40 MB) to GPU VRAM ONCE per generation
        dev = self.device
        cards_g = batch.cards.to(dev, non_blocking=True)
        pub_g = batch.public.to(dev, non_blocking=True)
        hist_g = batch.hist.to(dev, non_blocking=True)
        mask_g = batch.mask.to(dev, non_blocking=True)
        # Pad history dim ONCE to a multiple of 32 on CUDA so cuDNN GRU & torch.compile reuse workspaces
        if self.model.cfg.uses_gru and dev.type == "cuda" and hist_g.shape[1] > 1:
            pad_tail = (-int(hist_g.shape[1])) & 31
            if pad_tail:
                hist_g = F.pad(hist_g, (0, 0, 0, pad_tail))
                mask_g = F.pad(mask_g, (0, pad_tail))
        priv_g = batch.private.to(dev, non_blocking=True)
        bt_g = batch.belief_targets.to(dev, non_blocking=True)
        rec_g = batch.legal_rec.to(dev, non_blocking=True)
        offsets_g = batch.offsets.to(dev, dtype=torch.int64, non_blocking=True)
        picks_g = batch.picks.to(dev, dtype=torch.int64, non_blocking=True)
        old_lp_g = batch.old_logp.to(dev, non_blocking=True)
        targets_g = batch.targets.to(dev, dtype=torch.int64, non_blocking=True)
        teacher_picks = labels.picks.to(dev) if labels else None
        teacher_weights = labels.weights.to(dev) if labels else None
        high = (pub_g[:, 3] == 1) & (pub_g[:, 35:38].sum(1) >= 2)
        value_weights = None
        if self.plan and self.plan.high_value_weight != 1:
            value_weights = 1. + high.float() * (self.plan.high_value_weight - 1.)
            value_weights /= value_weights.mean()

        # 1. Frozen V_{phi_0} on GPU
        old_v_g = self._compute_old_v_gpu(cards_g, pub_g, hist_g, mask_g, priv_g, row_hist_len_np)
        t1 = time.perf_counter()
        old_v_s = t1 - t0

        # 2. Vectorized 85-bin lookup & guarded Actor advantages on GPU
        target_bins_g = torch.searchsorted(self._support_i64, targets_g)
        if self.plan:
            bins = target_bins_g.clamp_max(len(self._support_i64) - 1)
            valid = self._support_i64[bins] == targets_g
            if self.plan.mask_value:
                valid &= allowed_scores(pub_g, self._support_i64).gather(1, bins[:, None]).flatten()
            if not valid.all():
                raise ValueError("Return outside the current seat's value support")
        raw_adv_g = targets_g.float() / float(self.cfg.score_scale) - old_v_g
        raw_adv_std_t = raw_adv_g.std(unbiased=False)
        batch_rms_t = torch.sqrt((raw_adv_g * raw_adv_g).mean())

        batch_rms_val, raw_adv_std = torch.stack([batch_rms_t, raw_adv_std_t]).cpu().tolist()
        if not math.isfinite(batch_rms_val):
            raise FloatingPointError("Non-finite advantage RMS")
        self.adv_rms = self.cfg.adv_rms_ema * self.adv_rms + (1.0 - self.cfg.adv_rms_ema) * float(batch_rms_val)
        denom = max(1.0, self.adv_rms)
        norm_adv_g = raw_adv_g / denom

        if math.isfinite(self.cfg.adv_clip):
            adv_clip_frac_t = (norm_adv_g.abs() > self.cfg.adv_clip).float().mean()
            adv_all_g = norm_adv_g.clamp(-self.cfg.adv_clip, self.cfg.adv_clip)
        else:
            adv_clip_frac_t = torch.zeros((), device=dev, dtype=torch.float32)
            adv_all_g = norm_adv_g

        if getattr(self.model, "landlord_only", False):
            if not ((batch.public[:, 3] == 1) & (batch.public[:, 15] == 1)
                    & (batch.offsets.diff() > 1)).all():
                raise ValueError("P4-2 requires a landlord-only choice batch")
            adv_all_g = adv_all_g * focus_weights(pub_g)

        # 3. PPO epochs with GPU-resident slicing & one safety check per logical step
        self.model.train()
        uses_gru = self.model.cfg.uses_gru
        H_full = int(hist_g.shape[1])

        zero_s = torch.zeros((), device=dev, dtype=torch.float32)
        tot_loss_t = zero_s.clone()
        tot_pi_t = zero_s.clone()
        tot_v_t = zero_s.clone()
        tot_b_t = zero_s.clone()
        tot_ent_t = zero_s.clone()
        tot_kl_t = zero_s.clone()
        tot_clip_t = zero_s.clone()
        tot_teacher_t = zero_s.clone()
        tot_anchor_t = zero_s.clone()
        tot_grad_norm_t = zero_s.clone()
        grad_clipped_t = zero_s.clone()

        sizes = balanced_minibatches(N, self.cfg.minibatch_states)
        batch_sizes, batch_kls, batch_norms = [], [], []
        updated_rows = 0
        opt_steps = 0
        kl_stopped = False

        for _epoch in range(self.cfg.ppo_epochs):
            perm_np = self._rng.permutation(N)
            perm_g = torch.from_numpy(perm_np).to(dev, dtype=torch.int64, non_blocking=True)
            mb_start = 0
            for mb_B in sizes:
                mb_end = mb_start + mb_B
                mb_idx_np = perm_np[mb_start:mb_end]
                mb_idx_g = perm_g[mb_start:mb_end]
                mb_start = mb_end

                self.optimizer.zero_grad(set_to_none=True)

                mb_loss_t = zero_s.clone()
                mb_pi_t = zero_s.clone()
                mb_v_t = zero_s.clone()
                mb_b_t = zero_s.clone()
                mb_ent_t = zero_s.clone()
                mb_kl_t = zero_s.clone()
                mb_clip_t = zero_s.clone()
                mb_teacher_t = zero_s.clone()
                mb_anchor_t = zero_s.clone()

                # Split logical minibatch into GPU microbatches along state boundaries (pure CPU ints)
                sub_pos = 0
                while sub_pos < mb_B:
                    sub_end = sub_pos + 1
                    act_cnt = int(row_lens_np[mb_idx_np[sub_pos]])
                    while sub_end < mb_B and (sub_end - sub_pos) < self.cfg.microbatch_max_states:
                        nxt_a = int(row_lens_np[mb_idx_np[sub_end]])
                        if act_cnt + nxt_a > self.cfg.microbatch_max_actions:
                            break
                        act_cnt += nxt_a
                        sub_end += 1

                    sub_idx_np = mb_idx_np[sub_pos:sub_end]
                    sub_idx_g = mb_idx_g[sub_pos:sub_end]
                    sub_B = sub_end - sub_pos
                    sub_pos = sub_end
                    weight = float(sub_B) / float(mb_B)

                    if uses_gru and H_full > 1:
                        max_h = max(1, int(row_hist_len_np[sub_idx_np].max()))
                        pad_h = min(H_full, ((max_h + 31) // 32) * 32)
                        hist_mb = hist_g[sub_idx_g, :pad_h]
                        mask_mb = mask_g[sub_idx_g, :pad_h]
                    else:
                        hist_mb = hist_g[sub_idx_g]
                        mask_mb = mask_g[sub_idx_g]

                    rec_mb, off_mb, owner_mb = _slice_csr_gpu(rec_g, offsets_g, sub_idx_g, act_cnt)

                    loss, l_pi, l_v, l_b, ent, kl, clip_f, l_teacher, l_anchor = self._fwd_loss_fn(
                        cards_g[sub_idx_g],
                        pub_g[sub_idx_g],
                        hist_mb,
                        mask_mb,
                        rec_mb,
                        off_mb,
                        owner_mb,
                        priv_g[sub_idx_g],
                        bt_g[sub_idx_g],
                        picks_g[sub_idx_g],
                        old_lp_g[sub_idx_g],
                        adv_all_g[sub_idx_g],
                        target_bins_g[sub_idx_g],
                        value_weights[sub_idx_g] if value_weights is not None else None,
                        teacher_picks[sub_idx_g] if labels else None,
                        teacher_weights[sub_idx_g] if labels else None,
                    )
                    (loss * weight).backward()

                    with torch.no_grad():
                        mb_loss_t.add_(loss.detach(), alpha=weight)
                        mb_pi_t.add_(l_pi, alpha=weight)
                        mb_v_t.add_(l_v, alpha=weight)
                        mb_b_t.add_(l_b, alpha=weight)
                        mb_ent_t.add_(ent, alpha=weight)
                        mb_kl_t.add_(kl, alpha=weight)
                        mb_clip_t.add_(clip_f, alpha=weight)
                        mb_anchor_t.add_(l_anchor, alpha=weight)
                        mb_teacher_t.add_(l_teacher, alpha=weight)

                # Global grad norm clip across all heads (stays on GPU)
                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    self._trainable_params, self.cfg.grad_clip_norm
                )
                kl_value, norm_value, loss_value = torch.stack(
                    [mb_kl_t, grad_norm_t, mb_loss_t]
                ).tolist()
                if not all(map(math.isfinite, (kl_value, norm_value, loss_value))):
                    raise FloatingPointError("Non-finite PPO loss, KL or gradient norm")
                batch_sizes.append(mb_B)
                batch_kls.append(kl_value)
                batch_norms.append(norm_value)
                if kl_value > self.cfg.kl_stop:
                    self.optimizer.zero_grad(set_to_none=True)
                    kl_stopped = True
                    break
                self.optimizer.step()
                updated_rows += mb_B
                opt_steps += 1

                with torch.no_grad():
                    tot_loss_t.add_(mb_loss_t, alpha=mb_B)
                    tot_pi_t.add_(mb_pi_t, alpha=mb_B)
                    tot_v_t.add_(mb_v_t, alpha=mb_B)
                    tot_b_t.add_(mb_b_t, alpha=mb_B)
                    tot_ent_t.add_(mb_ent_t, alpha=mb_B)
                    tot_kl_t.add_(mb_kl_t, alpha=mb_B)
                    tot_clip_t.add_(mb_clip_t, alpha=mb_B)
                    tot_anchor_t.add_(mb_anchor_t, alpha=mb_B)
                    tot_teacher_t.add_(mb_teacher_t, alpha=mb_B)
                    tot_grad_norm_t.add_(grad_norm_t)
                    grad_clipped_t.add_((grad_norm_t > self.cfg.grad_clip_norm).float())

            if kl_stopped:
                break

        # Single D2H readback of all scalar metrics at end of generation
        stats_vals = torch.stack(
            [
                tot_loss_t,
                tot_pi_t,
                tot_v_t,
                tot_b_t,
                tot_ent_t,
                tot_kl_t,
                tot_clip_t,
                tot_grad_norm_t,
                grad_clipped_t,
                adv_clip_frac_t,
                tot_teacher_t,
                high.sum().float(),
                (raw_adv_g.square() * high).sum(),
                (high & (norm_adv_g.abs() > self.cfg.adv_clip)).sum().float(),
                tot_anchor_t,
            ]
        ).cpu().tolist()

        update_s = time.perf_counter() - t1
        inv = 1.0 / max(1, updated_rows)
        return TrainStats(
            loss_total=stats_vals[0] * inv,
            loss_pi=stats_vals[1] * inv,
            loss_v=stats_vals[2] * inv,
            loss_b=stats_vals[3] * inv,
            entropy=stats_vals[4] * inv,
            approx_kl=stats_vals[5] * inv,
            ppo_clip_frac=stats_vals[6] * inv,
            adv_clip_frac=float(stats_vals[9]),
            adv_rms=self.adv_rms,
            raw_adv_std=float(raw_adv_std),
            grad_norm_pre=stats_vals[7] / max(1, opt_steps),
            grad_clip_rate=stats_vals[8] / max(1, opt_steps),
            opt_steps=opt_steps,
            updated_rows=updated_rows,
            completed_epochs=updated_rows // N,
            minibatch_sizes=batch_sizes,
            minibatch_kl=batch_kls,
            minibatch_grad_norm=batch_norms,
            kl_early_stopped=kl_stopped,
            old_v_s=old_v_s,
            update_s=update_s,
            loss_teacher=stats_vals[10] * inv,
            loss_anchor=stats_vals[14] * inv,
            teacher_counts=labels.counts if labels else {},
            teacher_s=teacher_s,
            high_rows=int(stats_vals[11]),
            high_value_rmse=(math.sqrt(stats_vals[12] / stats_vals[11]) * self.cfg.score_scale
                             if stats_vals[11] else None),
            high_adv_clip_frac=stats_vals[13] / stats_vals[11] if stats_vals[11] else None,
        )

    def publish(self) -> PolicyOnly:
        """Export current Critic-free PolicyOnly snapshot on target device."""
        pol = self.model.export_policy().to(self.device)
        pol.eval()
        return pol
