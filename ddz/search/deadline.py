from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable, Sequence, Tuple

import numpy as np
import torch
import yaml

from ddz import _ddz_search_cpp
from ddz.env.finish import best_finish
from ddz.env.types import Action, ActorBatch, CSR, Phase, PolicyView
from ddz.nn.export import PolicyOnly
from ddz.obs.encoder import Encoder
from ddz.search.candidates import select_root_candidates
from ddz.search.endgame import should_use_endgame, solve_endgame_batch
from ddz.search.rollout import run_rollout_batch
from ddz.search.sampler import enumerate_worlds, sample_worlds

_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


@dataclass(frozen=True)
class SearchProfile:
    profile_id: str
    root_width: int
    batch_worlds: int
    max_worlds: int
    endgame_cards: int
    endgame_single_trigger_cards: int
    endgame_single_max_total: int
    kappa: float
    soft_budget_ms: int
    stop_dispatch_ms: int
    stop_wait_ms: int
    hard_deadline_ms: int
    tau_b: float = 1.0
    rollout_temperature: float = 1.0
    num_threads: int = 8
    incremental_gru: bool = True
    uniform_belief: bool = False
    adaptive_batches: bool = False
    opening_width: int = 0
    opening_worlds: int = 0
    partner_worlds: int = 0
    refine_se: float = 2.

    def __post_init__(self):
        if (self.opening_width < 0 or (self.opening_width and self.opening_width < self.root_width)
                or any(n and n < self.max_worlds for n in (self.opening_worlds, self.partner_worlds))
                or not np.isfinite(self.refine_se) or self.refine_se < 0):
            raise ValueError("Invalid targeted search budget")
        if not (0 <= self.soft_budget_ms <= self.stop_dispatch_ms <= self.stop_wait_ms
                <= self.hard_deadline_ms and self.hard_deadline_ms > 0):
            raise ValueError("Invalid deadline milestones")
        if (self.root_width < 1 or self.num_threads < 1 or self.max_worlds < 0
                or (self.max_worlds and self.batch_worlds <= 0)
                or min(self.endgame_cards, self.endgame_single_trigger_cards, self.endgame_single_max_total) < 0
                or any(type(x) is not bool for x in (self.incremental_gru, self.uniform_belief, self.adaptive_batches))
                or not np.isfinite([self.tau_b, self.rollout_temperature, self.kappa]).all()
                or self.tau_b <= 0 or self.rollout_temperature < 0 or self.kappa < 0):
            raise ValueError("Invalid search parameters")

    def profile_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def load_search_profile(profile_id: str, config_dir: Path | None = None) -> SearchProfile:
    if profile_id == "none":
        return SearchProfile(
            profile_id="none",
            root_width=1,
            batch_worlds=0,
            max_worlds=0,
            endgame_cards=0,
            endgame_single_trigger_cards=0,
            endgame_single_max_total=0,
            kappa=0.0,
            soft_budget_ms=0,
            stop_dispatch_ms=0,
            stop_wait_ms=1000,
            hard_deadline_ms=1000,
        )
    base = config_dir or _CONFIG_DIR
    path = base / f"{profile_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Search profile not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if str(raw["profile_id"]) != profile_id:
        raise ValueError("Search profile ID mismatch")
    return SearchProfile(
        profile_id=str(raw["profile_id"]),
        root_width=int(raw["root_width"]),
        batch_worlds=int(raw["batch_worlds"]),
        max_worlds=int(raw["max_worlds"]),
        endgame_cards=int(raw["endgame_cards"]),
        endgame_single_trigger_cards=int(raw.get("endgame_single_trigger_cards", 4)),
        endgame_single_max_total=int(raw.get("endgame_single_max_total", 18)),
        kappa=float(raw["kappa"]),
        soft_budget_ms=int(raw["soft_budget_ms"]),
        stop_dispatch_ms=int(raw["stop_dispatch_ms"]),
        stop_wait_ms=int(raw["stop_wait_ms"]),
        hard_deadline_ms=int(raw["hard_deadline_ms"]),
        tau_b=float(raw.get("tau_b", 1.)),
        rollout_temperature=float(raw.get("rollout_temperature", 1.)),
        num_threads=int(raw.get("num_threads", 8)),
        incremental_gru=raw.get("incremental_gru", True),
        uniform_belief=raw.get("uniform_belief", False),
        adaptive_batches=raw.get("adaptive_batches", False),
        opening_width=int(raw.get("opening_width", 0)),
        opening_worlds=int(raw.get("opening_worlds", 0)),
        partner_worlds=int(raw.get("partner_worlds", 0)),
        refine_se=float(raw.get("refine_se", 2.)),
    )


@dataclass(frozen=True)
class CandidateScore:
    action: Action
    prior_prob: float
    mean_score: float       # expected root raw score across evaluated worlds
    mean_diff: float        # mean(G_w(a) - G_w(a_0))
    std_diff: float         # sample std of paired diffs
    j_score: float          # J(a) = mean_diff - kappa * std_diff / sqrt(n)


@dataclass(frozen=True)
class SearchDecision:
    action: Action
    mode: str
    switched_from_prior: bool
    worlds_completed: int
    batches_completed: int
    nodes_searched: int
    elapsed_ms: float
    candidates: Tuple[CandidateScore, ...]
    beta_15x3: np.ndarray | None = None
    discarded_batches: int = 0
    tau_b: float = 1.
    focus: str = ""


def _rollout_budget(view: PolicyView, legal_count: int, p: SearchProfile) -> tuple[str, int, int]:
    """Public seat indices are relative to the observer. Called only outside endgames."""
    pub = view.public
    if ((p.opening_width or p.opening_worlds) and legal_count > p.root_width
            and pub[15] and pub[22] and pub[26] == 0):
        return "opening", p.opening_width or p.root_width, p.opening_worlds or p.max_worlds
    if p.partner_worlds and ((pub[16] and pub[21]) or (pub[17] and pub[20])):
        return "partner", p.root_width, p.partner_worlds
    return "", p.root_width, p.max_worlds


def _needs_refinement(scores: np.ndarray, best: int, margin: float) -> bool:
    """Is any other move competitive against the selected move on the same deals?

    A scheduling heuristic only. No repeated testing claim or score adjustment.
    Identical score columns give no evidence that another batch will help.
    """
    if len(scores) < 2:
        return True
    gaps = scores[:, best:best+1].astype(np.float64) - scores
    se = gaps.std(axis=0, ddof=1) / np.sqrt(len(scores))
    return bool(np.any((se > 0) & (gaps.mean(axis=0) <= margin * se)))


def _select_by_paired_diff(
    actions: Sequence[Action],
    prior_probs: np.ndarray,
    prior_logits: np.ndarray,
    scores_wk: np.ndarray,
    kappa: float,
) -> Tuple[int, Tuple[CandidateScore, ...]]:
    """SPEC Section 5.3 paired-difference switching rule: J(a) = d_bar - kappa * s_d / sqrt(n)."""
    n, K = scores_wk.shape
    base = scores_wk[:, 0:1].astype(np.float64)  # candidate 0 is always a_0
    diffs = scores_wk.astype(np.float64) - base
    means = scores_wk.astype(np.float64).mean(axis=0)
    d_bar = diffs.mean(axis=0)
    if n > 1:
        s_d = diffs.std(axis=0, ddof=1)
        j_vals = d_bar - float(kappa) * s_d / np.sqrt(float(n))
    else:
        s_d = np.zeros(K, dtype=np.float64)
        j_vals = d_bar.copy()
    j_vals[0] = 0.0

    # Pick highest strictly positive J(a); ties broken by root prior then canonical action key
    best_idx = 0
    best_tuple = (0.0, float(prior_logits[0]), actions[0].key)
    for k in range(1, K):
        if not np.isfinite(j_vals[k]) or j_vals[k] <= 0.0:
            continue
        # Higher J, higher prior logit, smaller canonical key
        if (
            j_vals[k] > best_tuple[0]
            or (j_vals[k] == best_tuple[0] and float(prior_logits[k]) > best_tuple[1])
            or (
                j_vals[k] == best_tuple[0]
                and float(prior_logits[k]) == best_tuple[1]
                and actions[k].key < best_tuple[2]
            )
        ):
            best_idx = k
            best_tuple = (float(j_vals[k]), float(prior_logits[k]), actions[k].key)

    c_infos = tuple(
        CandidateScore(
            action=actions[k],
            prior_prob=float(prior_probs[k]),
            mean_score=float(means[k]),
            mean_diff=float(d_bar[k]),
            std_diff=float(s_d[k]),
            j_score=float(j_vals[k]),
        )
        for k in range(K)
    )
    return best_idx, c_infos


def _select_by_weighted_expectation(
    actions: Sequence[Action],
    prior_probs: np.ndarray,
    prior_logits: np.ndarray,
    scores_wk: np.ndarray,
    world_probs: np.ndarray,
) -> Tuple[int, Tuple[CandidateScore, ...]]:
    """SPEC Section 5.3 exact full-enumeration weighted expectation comparison."""
    w = world_probs.astype(np.float64)
    w = w / w.sum()
    exp_scores = (w[:, None] * scores_wk.astype(np.float64)).sum(axis=0)
    diffs = exp_scores - exp_scores[0]

    best_idx = 0
    for k in range(1, len(actions)):
        if (
            exp_scores[k] > exp_scores[best_idx]
            or (exp_scores[k] == exp_scores[best_idx] and float(prior_logits[k]) > float(prior_logits[best_idx]))
            or (
                exp_scores[k] == exp_scores[best_idx]
                and float(prior_logits[k]) == float(prior_logits[best_idx])
                and actions[k].key < actions[best_idx].key
            )
        ):
            best_idx = k

    c_infos = tuple(
        CandidateScore(
            action=actions[k],
            prior_prob=float(prior_probs[k]),
            mean_score=float(exp_scores[k]),
            mean_diff=float(diffs[k]),
            std_diff=0.0,
            j_score=float(diffs[k]),
        )
        for k in range(len(actions))
    )
    return best_idx, c_infos


class SearchPolicy:
    """Cooperative deadline checks. Use TimedSearch to isolate blocking inference."""

    def __init__(
        self,
        policy: PolicyOnly,
        profile: SearchProfile,
        continuation_policy: PolicyOnly | None = None,
        device: torch.device | str = "auto",
        finish_guard: bool = False,
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.policy = policy.to(self.device).eval()
        self.continuation = (continuation_policy or policy).to(self.device).eval()
        self.profile = profile
        self.finish_guard = finish_guard
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self._enc = Encoder()

    @torch.inference_mode()
    def warmup(self) -> None:
        """Pre-warm CUDA kernels so cold-start overhead never eats into first move deadline."""
        obs = ActorBatch(
            cards=torch.zeros((2, 7, 15), dtype=torch.uint8, device=self.device),
            public=torch.zeros((2, 109), dtype=torch.uint8, device=self.device),
            hist=torch.zeros((2, 4, 20), dtype=torch.uint8, device=self.device),
            mask=torch.zeros((2, 4), dtype=torch.bool, device=self.device),
        )
        rec = torch.zeros((2, 19), dtype=torch.uint8, device=self.device)
        rec[:, 16] = 15
        csr = CSR(rec=rec, offsets=torch.tensor([0, 1, 2], dtype=torch.int32, device=self.device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            _ = self.policy(obs, csr)
            if self.continuation is not self.policy:
                _ = self.continuation(obs, csr)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def _root_forward(
        self,
        view: PolicyView,
        legal: Sequence[Action],
    ) -> Tuple[np.ndarray, np.ndarray]:
        obs = self._enc.actor([view], full_history=self.policy.cfg.uses_gru)
        csr = self._enc.actions([legal])
        obs_d = ActorBatch(
            cards=obs.cards.to(self.device),
            public=obs.public.to(self.device),
            hist=obs.hist.to(self.device),
            mask=obs.mask.to(self.device),
        )
        csr_d = CSR(rec=csr.rec.to(self.device), offsets=csr.offsets.to(self.device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logits, belief = self.policy(obs_d, csr_d)
        return logits.float().cpu().numpy(), belief[0].float().cpu().numpy()

    def analyze(
        self,
        view: PolicyView,
        legal: Sequence[Action],
        fallback: Action | None = None,
        deadline_ns: int | None = None,
        rng: np.random.Generator | None = None,
        on_progress: Callable[[SearchDecision], None] | None = None,
    ) -> SearchDecision:
        t0_ns = _ddz_search_cpp.steady_clock_ns()
        p = self.profile
        if not legal:
            raise ValueError("No legal actions")
        safe_fallback = fallback if fallback in legal else legal[0]
        if deadline_ns is None:
            deadline_ns = t0_ns + p.hard_deadline_ms * 1_000_000

        # Watchdog deadline milestones (respect both profile budgets and caller hard deadline)
        soft_ns = min(deadline_ns, t0_ns + p.soft_budget_ms * 1_000_000)
        stop_dispatch_ns = min(deadline_ns, t0_ns + p.stop_dispatch_ms * 1_000_000)
        stop_wait_ns = min(deadline_ns, t0_ns + p.stop_wait_ms * 1_000_000)

        # 1. Forced unique legal action -> instant return!
        if len(legal) == 1:
            return SearchDecision(
                action=legal[0],
                mode="unique",
                switched_from_prior=False,
                worlds_completed=0,
                batches_completed=0,
                nodes_searched=0,
                elapsed_ms=(_ddz_search_cpp.steady_clock_ns() - t0_ns) / 1e6,
                candidates=(CandidateScore(legal[0], 1.0, 0.0, 0.0, 0.0, 0.0),),
                beta_15x3=None,
            )

        if self.finish_guard:
            finish = best_finish(view, legal)
            if finish is not None:
                return SearchDecision(
                    action=finish, mode="maximal_finish", switched_from_prior=False,
                    worlds_completed=0, batches_completed=0, nodes_searched=0,
                    elapsed_ms=(_ddz_search_cpp.steady_clock_ns() - t0_ns) / 1e6,
                    candidates=(),
                )

        if _ddz_search_cpp.steady_clock_ns() >= stop_wait_ns:
            return SearchDecision(
                action=safe_fallback,
                mode="fallback_env",
                switched_from_prior=False,
                worlds_completed=0,
                batches_completed=0,
                nodes_searched=0,
                elapsed_ms=(_ddz_search_cpp.steady_clock_ns() - t0_ns) / 1e6,
                candidates=(CandidateScore(safe_fallback, 1.0, 0.0, 0.0, 0.0, 0.0),),
                beta_15x3=None,
            )

        # 2. Root neural forward (prior logits + belief marginal logits)
        logits_np, beta_np = self._root_forward(view, legal)
        if not np.isfinite(logits_np).all() or _ddz_search_cpp.steady_clock_ns() >= stop_wait_ns:
            return SearchDecision(safe_fallback, "fallback_env", False, 0, 0, 0,
                                  (_ddz_search_cpp.steady_clock_ns() - t0_ns) / 1e6, ())
        if p.uniform_belief or not np.isfinite(beta_np).all():
            beta_np = np.zeros_like(beta_np)
        shifted = logits_np.astype(np.float64) - float(logits_np.max())
        probs_np = np.exp(shifted)
        probs_np /= probs_np.sum()

        order = sorted(range(len(legal)), key=lambda i: (-float(logits_np[i]), legal[i].key))
        a0 = legal[order[0]]

        # Auction / Double OR pure-policy profile -> return root policy top-1 immediately
        if view.phase != Phase.PLAY or p.profile_id == "none" or p.max_worlds <= 0:
            top_cands = tuple(
                CandidateScore(legal[i], float(probs_np[i]), 0.0, 0.0, 0.0, 0.0)
                for i in order[: min(6, len(legal))]
            )
            return SearchDecision(
                action=a0,
                mode="bid_policy" if view.phase != Phase.PLAY else "policy_only",
                switched_from_prior=False,
                worlds_completed=0,
                batches_completed=0,
                nodes_searched=0,
                elapsed_ms=(_ddz_search_cpp.steady_clock_ns() - t0_ns) / 1e6,
                candidates=top_cands,
                beta_15x3=beta_np,
                tau_b=p.tau_b,
            )

        # 3. Endgame exact solver vs Normal batched IS-Rollout
        my_hand_size = int(view.cards[0].sum())
        use_endgame = should_use_endgame(
            view,
            endgame_cards=p.endgame_cards,
            single_trigger_cards=p.endgame_single_trigger_cards,
            single_max_total=p.endgame_single_max_total,
        )

        # Endgame prefers ALL legal root moves; normal play uses mandatory-recall width
        if use_endgame:
            focus, cand_width, limit = "", len(legal), p.max_worlds
        else:
            focus, cand_width, limit = _rollout_budget(view, len(legal), p)
        sel = select_root_candidates(legal, logits_np, my_hand_size=my_hand_size, width=cand_width)

        local_rng = rng if rng is not None else np.random.default_rng()
        clock = _ddz_search_cpp.steady_clock_ns
        nodes = completed = batches = discarded = best = 0
        infos = tuple(CandidateScore(a, float(q), 0., 0., 0., 0.)
                      for a, q in zip(sel.actions, sel.prior_probs, strict=True))

        def decision(mode):
            return SearchDecision(sel.actions[best], mode, best != 0, completed, batches, nodes,
                                  (clock() - t0_ns) / 1e6, infos, beta_np, discarded, p.tau_b, focus)

        if on_progress:
            on_progress(decision("fallback_policy"))
        if clock() >= stop_dispatch_ns:
            return decision("fallback_policy")

        if use_endgame:
            enum = enumerate_worlds(view, beta_np, max_worlds=p.max_worlds, tau_b=p.tau_b)
            if not enum.feasible or clock() >= stop_dispatch_ns:
                return decision("fallback_policy")
            if enum.complete and len(enum.worlds):
                # Extended endgames can contain a very expensive, unlikely deal.
                # Draw a complete IID batch before solving the remaining worlds.
                # Reuse its unique rows exactly once in the final expectation.
                remaining = np.arange(len(enum.worlds))
                pilot_size = min(p.batch_worlds, p.num_threads)
                if (p.adaptive_batches and view.public[23:26].sum() > p.endgame_cards
                        and len(remaining) > pilot_size):
                    draws = local_rng.choice(len(remaining), size=pilot_size, p=enum.probs)
                    unique, inverse = np.unique(draws, return_inverse=True)
                    ok, pilot, count = solve_endgame_batch(
                        view, sel.matrix, enum.worlds[unique], stop_wait_ns, num_threads=p.num_threads)
                    nodes += count
                    if not ok or clock() >= stop_wait_ns or not np.isfinite(pilot).all():
                        discarded = 1
                        return decision("fallback_policy")
                    best, infos = _select_by_paired_diff(
                        sel.actions, sel.prior_probs, sel.prior_logits, pilot[inverse], p.kappa)
                    completed, batches = pilot_size, 1
                    if on_progress:
                        on_progress(decision("endgame_sample"))
                    if clock() >= stop_dispatch_ns:
                        return decision("endgame_sample")
                    remaining = np.setdiff1d(remaining, unique, assume_unique=True)
                ok, scores, count = solve_endgame_batch(
                    view, sel.matrix, enum.worlds[remaining] if batches else enum.worlds,
                    stop_wait_ns, num_threads=p.num_threads)
                nodes += count
                if not ok or clock() >= stop_wait_ns or not np.isfinite(scores).all():
                    discarded = 1
                    return decision("endgame_sample" if batches else "fallback_policy")
                if batches:
                    full = np.empty((len(enum.worlds), len(sel.actions)), dtype=scores.dtype)
                    full[unique], full[remaining] = pilot, scores
                    scores = full
                best, infos = _select_by_weighted_expectation(
                    sel.actions, sel.prior_probs, sel.prior_logits, scores, enum.probs)
                completed, batches = len(enum.worlds), batches + 1
                return decision("endgame_enum")

        mode = "endgame_sample" if use_endgame else "rollout"
        all_scores = []
        previous = None
        last_duration = 0
        while completed < limit:
            start = clock()
            if start >= stop_dispatch_ns:
                break
            # Preserve the exact base batch boundaries, even for a short last batch.
            target = p.max_worlds if completed < p.max_worlds else limit
            size = min(p.batch_worlds, target - completed)
            if p.adaptive_batches and last_duration:
                # Each rollout pays fixed per-ply latency. Don't launch a batch
                # unlikely to finish, even if more sampled worlds would fit.
                if start + last_duration * 1.2 >= stop_wait_ns:
                    break
            samp = sample_worlds(view, beta_np, num_worlds=size, tau_b=p.tau_b,
                                 seed=int(local_rng.integers(1, 2**62, dtype=np.int64)))
            if not samp.feasible or len(samp.worlds) != size or clock() >= stop_dispatch_ns:
                break
            if use_endgame:
                ok, scores, count = solve_endgame_batch(
                    view, sel.matrix, samp.worlds, stop_wait_ns, num_threads=p.num_threads)
                nodes += count
            else:
                ok, scores = run_rollout_batch(
                    view, sel.matrix, samp.worlds, self.continuation, self.device,
                    base_seed=int(local_rng.integers(1, 2**62, dtype=np.int64)),
                    deadline_ns=stop_wait_ns, temperature=p.rollout_temperature,
                    num_threads=p.num_threads, incremental_gru=p.incremental_gru)
            if (not ok or clock() >= stop_wait_ns or scores.shape != (size, len(sel.actions))
                    or not np.isfinite(scores).all()):
                discarded += 1
                break

            all_scores.append(scores)
            completed += size
            batches += 1
            paired = np.concatenate(all_scores)
            best, infos = _select_by_paired_diff(
                sel.actions, sel.prior_probs, sel.prior_logits, paired, p.kappa)
            if on_progress and completed < limit:
                on_progress(decision(mode))
            if (p.max_worlds <= completed < limit
                    and not _needs_refinement(paired, best, p.refine_se)):
                break
            now = clock()
            last_duration = now - start
            if previous == best and now >= soft_ns:
                break
            previous = best

        return decision(mode if batches else "fallback_policy")

    def act(
        self,
        view: PolicyView,
        legal: Sequence[Action],
        fallback: Action,
        deadline_ns: int,
        rng: np.random.Generator | None = None,
    ) -> Action:
        return self.analyze(view, legal, fallback=fallback, deadline_ns=deadline_ns, rng=rng).action
