from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
from typing import Callable, Sequence, Tuple

import numpy as np
import torch
import yaml

from ddz import _ddz_search_cpp
from ddz.env.finish import best_finish
from ddz.env.types import Action, ActionKind, ActorBatch, CSR, Phase, PolicyView
from ddz.nn.export import PolicyOnly
from ddz.nn.matchup import restore as load_matchup
from ddz.nn.response import restore as load_payoff
from ddz.obs.encoder import Encoder
from ddz.search.candidates import SelectedCandidates, select_root_candidates
from ddz.search.defense import (DefenseReport, compare_replies, critical_replies, critical_response,
                                is_defensive, stress_support)
from ddz.search.endgame import should_use_endgame, solve_endgame_batch
from ddz.search.landlord import (BOMBS, downside_penalty, high_stakes, initiative_penalty,
                                 phase_name, plan_indices, robust_gain)
from ddz.search.opponent import FarmerHands, infer_hands, load_opponent
from ddz.search.payoff import PayoffReport, cover_credit, predict
from ddz.search.rollout import run_rollout_batch
from ddz.search.styles import StyleReport, assess, finalists, style_panel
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
    opponent_model: str = ""
    response_gap_scale: float = 1.
    payoff_model: str = ""

    def __post_init__(self):
        if (self.profile_id in ("landlord7", "landlord8")) != bool(self.payoff_model):
            raise ValueError("landlord7 and landlord8 require a payoff model")
        if not 0 <= self.response_gap_scale <= 1:
            raise ValueError("Invalid response gap calibration")
        if (self.profile_id in ("landlord4", "landlord5", "landlord6", "landlord7", "landlord8")) != bool(self.opponent_model):
            raise ValueError("landlord4 through landlord8 require a separate farmer count estimator")
        if self.profile_id in ("landlord3", "landlord4", "landlord5", "landlord6", "landlord7", "landlord8") and not 2 <= self.batch_worlds <= self.max_worlds - 2:
            raise ValueError("Landlord screening and confirmation each need at least two worlds")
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
        data = asdict(self)
        if not self.payoff_model:
            data.pop("payoff_model")
        if self.profile_id != "landlord6":
            data.pop("response_gap_scale")
        if not self.opponent_model:
            data.pop("opponent_model")  # Keep older profile identities stable.
        raw = json.dumps(data, sort_keys=True).encode("utf-8")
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
        payoff_model=raw.get("payoff_model", ""),
        response_gap_scale=float(raw.get("response_gap_scale", 1.)),
        opponent_model=raw.get("opponent_model", ""),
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
    screening: Tuple[CandidateScore, ...] = ()
    screen_worlds: int = 0
    risk_penalty: float = 0.
    posterior: FarmerHands | None = None
    kept_rates: tuple[float, ...] = ()
    control_penalty: float = 0.
    stress_gain: float | None = None
    stress_worlds: int = 0
    style_report: StyleReport | None = None
    defense_report: DefenseReport | None = None
    payoff_report: PayoffReport | None = None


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
        self.opponent = (load_opponent(_CONFIG_DIR.parent / profile.opponent_model)
                         if profile.opponent_model and not profile.uniform_belief else None)
        loader = load_matchup if profile.profile_id == "landlord8" else load_payoff
        self.payoff = (loader(_CONFIG_DIR.parent / profile.payoff_model, policy).to(self.device)
                       if profile.payoff_model else None)
        self.finish_guard = finish_guard
        # The pure-policy advisor uses the same FP32 scores and decision
        # thresholds as the promotion arena, including on BF16-capable GPUs.
        self.use_bf16 = (profile.max_worlds > 0 and self.device.type == "cuda"
                         and torch.cuda.is_bf16_supported())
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

    def _score_worlds(self, view, matrix, worlds, rng, stop, endgame, **options):
        """Score all root alternatives on the same worlds under one deadline."""
        p = self.profile
        if endgame:
            return solve_endgame_batch(view, matrix, worlds, stop, num_threads=p.num_threads)
        ok, scores = run_rollout_batch(
            view, matrix, worlds, self.continuation, self.device,
            base_seed=int(rng.integers(1, 2**62, dtype=np.int64)), deadline_ns=stop,
            temperature=p.rollout_temperature, num_threads=p.num_threads,
            incremental_gru=p.incremental_gru, **options)
        return ok, scores, 0

    def _compare_paths(
        self, view: PolicyView, sel: SelectedCandidates, beta: np.ndarray,
        rng: np.random.Generator, start: int, dispatch: int, stop: int, endgame: bool,
        on_progress: Callable[[SearchDecision], None] | None, posterior: FarmerHands | None,
    ) -> SearchDecision:
        """Screen all plans on common hands. Only a fresh head-to-head can switch."""
        p = self.profile
        clock = _ddz_search_cpp.steady_clock_ns
        focus = phase_name(view)
        nodes = 0
        screen = ()
        total = p.max_worlds
        rates, control = (), 0.
        stress_gain, stress_worlds = None, 0
        adapted = (p.profile_id == "landlord5" and high_stakes(view)
                   and focus in ("opening", "response") and not endgame)
        defending = (p.profile_id == "landlord6" and focus == "response"
                     and high_stakes(view) and not endgame)
        pilot = p.batch_worlds * (2 if defending else 1)
        payoff = None
        if self.payoff is not None and focus == "response" and high_stakes(view) and not endgame:
            payoff = predict(self.payoff, self.policy, self._enc, view, sel, self.device)
        defense_report = None
        style_report = None

        def decide(mode, confirmed=(), pick=0, discarded=0, penalty=0.):
            tested = pilot if screen else 0
            worlds = total if confirmed else tested
            infos = confirmed or screen
            return SearchDecision(
                action=infos[pick].action if infos else sel.actions[0],
                mode=mode, switched_from_prior=bool(pick), worlds_completed=worlds,
                batches_completed=int(bool(screen)) + int(bool(confirmed)), nodes_searched=nodes,
                elapsed_ms=(clock() - start) / 1e6, candidates=infos, beta_15x3=beta,
                discarded_batches=discarded, tau_b=p.tau_b, focus=focus,
                screening=screen, screen_worlds=tested, risk_penalty=penalty,
                posterior=posterior, kept_rates=rates, control_penalty=control,
                stress_gain=stress_gain, stress_worlds=stress_worlds, style_report=style_report,
                defense_report=defense_report, payoff_report=payoff,
            )

        def evaluate(matrix, size, *, panels=False, **options):
            nonlocal nodes
            if clock() >= dispatch:
                return None
            seed = int(rng.integers(1, 2**62))
            sample = (posterior.sample(size, seed) if posterior is not None else
                      sample_worlds(view, beta, size, p.tau_b, seed))
            if not sample.feasible or len(sample.worlds) != size or clock() >= dispatch:
                return None
            worlds = sample.worlds
            if panels:
                worlds = np.repeat(worlds, 4, axis=0)
                options["farmer_styles"] = style_panel(view, size)
            elif adapted:
                options["farmer_styles"] = style_panel(view, (size+3)//4)[:size]
            ok, scores, count = self._score_worlds(view, matrix, worlds, rng, stop, endgame, **options)
            nodes += count
            if (ok and clock() < stop and scores.shape == (len(worlds), len(matrix))
                    and np.isfinite(scores).all()):
                return scores
            return None

        scores = evaluate(sel.matrix, pilot)
        if scores is None:
            return decide("fallback_policy", discarded=1)
        challenger, screen = _select_by_paired_diff(
            sel.actions, sel.prior_probs, sel.prior_logits, scores, 0.5)
        mode = "endgame_sample" if endgame else "landlord_paths"
        if (not challenger and adapted and focus == "response"
                and sel.actions[0].kind in BOMBS and sel.actions[0].n < view.public[23]):
            # An immediate bomb raises both sides' exposure. Always verify the
            # alternative of holding it, even when the pilot sample favored it.
            challenger = next((i for i, move in enumerate(sel.actions)
                               if move.kind == ActionKind.PASS), 0)
        if not challenger and payoff is not None and payoff.proposal:
            challenger = next(i for i, move in enumerate(sel.actions) if payoff.matches(move))
        critical = defending and critical_response(view, sel.actions)
        replies = critical_replies(view, sel.actions, challenger) if defending else []
        if not challenger and len(replies) < 2:
            return decide(mode)
        if on_progress:
            on_progress(decide("fallback_policy"))

        if adapted:
            # Repeat each fresh deal across all four scenarios, then collapse
            # style rows before computing uncertainty at the deal level.
            indices = finalists(sel.actions, challenger, focus == "response")
            size = total - p.batch_worlds
            shape = (size*4, len(indices))
            kept = np.empty(shape, bool) if focus == "opening" else None
            early = np.empty(shape, bool)
            raw = evaluate(sel.matrix[indices], size, panels=True, kept_lead=kept, early_loss=early)
            if raw is None:
                return decide("fallback_policy", discarded=1)
            if kept is not None:
                rates = tuple(map(float, kept.mean(0)))
            # Require a larger margin when testing more than one alternative.
            kappa = max(2., p.kappa) + .25*(len(indices)-2)
            options = []
            for column, idx in enumerate(indices[1:], 1):
                pair = [0, idx]
                cols = [0, column]
                moves = (sel.actions[0], sel.actions[idx])
                scores, report, penalty = assess(
                    view, moves, raw[:, cols], kept, early[:, cols])
                _, confirmed = _select_by_paired_diff(
                    moves, sel.prior_probs[pair], sel.prior_logits[pair], scores, kappa)
                margin = confirmed[1].j_score - penalty - report.penalty
                options.append((report.approved and margin > 0, margin, confirmed, report, penalty))
            switch, _, confirmed, report, penalty = max(options, key=lambda x: x[:2])
            style_report = replace(report, alternatives=len(options))
            control = report.penalty
            return decide(mode, confirmed, int(switch), penalty=penalty)

        if defending:
            total = p.opening_worlds or p.max_worlds
            # Spend the extra budget on independent hands for critical
            # decisions. Bound trajectory count when there are many covers.
            size = (total - p.batch_worlds) * (2 if critical and len(replies) <= 3 else 1)
            total = pilot + size
            early = np.empty((size, len(replies)), bool)
            counter = np.empty_like(early)
            raw = evaluate(sel.matrix[replies], size, early_loss=early, counter_bomb=counter)
            if raw is None:
                return decide("fallback_policy", discarded=1)
            kappa = max(2., p.kappa) + .25*(len(replies)-2)
            options = []
            for column, idx in enumerate(replies[1:], 1):
                pair, cols = [0, idx], [0, column]
                moves = (sel.actions[0], sel.actions[idx])
                scores = raw[:, cols]
                report, robust = compare_replies(scores, early[:, cols], counter[:, cols],
                                                  p.response_gap_scale, len(replies)-1,
                                                  is_defensive(view.cards[0], moves[1]))
                _, confirmed = _select_by_paired_diff(
                    moves, sel.prior_probs[pair], sel.prior_logits[pair], scores, kappa)
                penalty = downside_penalty(scores)
                # Keep the displayed payout raw. Apply calibration only to the
                # decision margin, leaving the uncertainty deduction intact.
                cost = confirmed[1].mean_diff - report.calibrated_gain + report.adjustment
                margin = confirmed[1].j_score - penalty - cost
                options.append((robust and margin > 0, margin, pair, confirmed, penalty, cost, report))
            switch, _, pair, confirmed, penalty, control, defense_report = max(options, key=lambda x: x[:2])
            risky = True
        else:
            pair = [0, challenger]
            moves = tuple(sel.actions[i] for i in pair)
            risky = high_stakes(view) or any(a.kind in BOMBS for a in moves)
            if risky or focus == "opening":
                total = p.opening_worlds or p.max_worlds
            check_control = (posterior is not None and not endgame and focus == "lead"
                             and high_stakes(view))
            kept = np.empty((total - p.batch_worlds, 2), dtype=bool) if check_control else None
            check_proposal = payoff is not None and payoff.matches(moves[1])
            options = {}
            if check_proposal:
                early = np.empty((total - p.batch_worlds, 2), bool)
                counter = np.empty_like(early)
                options.update(early_loss=early, counter_bomb=counter)
            scores = evaluate(sel.matrix[pair], total - p.batch_worlds, kept_lead=kept, **options)
            if scores is None:
                return decide("fallback_policy", discarded=1)
            _, confirmed = _select_by_paired_diff(
                moves, sel.prior_probs[pair], sel.prior_logits[pair], scores,
                max(2., p.kappa) if risky else p.kappa)
            penalty = downside_penalty(scores) if risky else 0.
            if kept is not None:
                rates = tuple(map(float, kept.mean(0)))
                control = initiative_penalty(scores, kept)
            if check_proposal:
                credit = cover_credit(payoff, moves[1], scores, early, counter)
                payoff = replace(payoff, credit=credit)
                control = -credit
            switch = confirmed[1].j_score > penalty + control and robust_gain(scores)
        if switch and posterior is not None and risky and not endgame:
            # Separate check against less predictable farmers. Do not mix its
            # scores into the ordinary confirmation or alter landlord play.
            size = p.max_worlds - p.batch_worlds
            if critical:
                size *= 2
            stress = evaluate(sel.matrix[pair], size, farmer_temperature=1.)
            if stress is None:
                return decide("fallback_policy", confirmed, discarded=1, penalty=penalty)
            stress_gain = float((stress[:, 1] - stress[:, 0]).mean())
            stress_worlds = size
            switch = stress_support(stress, defense_report)
        return decide(mode, confirmed, int(bool(switch)), penalty=penalty)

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

        paths = p.profile_id in ("landlord3", "landlord4", "landlord5", "landlord6", "landlord7", "landlord8")
        landlord_play = view.phase == Phase.PLAY and bool(view.public[15])
        if self.finish_guard and (not paths or landlord_play):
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
        valid_belief = bool(np.isfinite(beta_np).all())
        if p.uniform_belief or not valid_belief:
            beta_np = np.zeros_like(beta_np)
        shifted = logits_np.astype(np.float64) - float(logits_np.max())
        probs_np = np.exp(shifted)
        probs_np /= probs_np.sum()

        order = sorted(range(len(legal)), key=lambda i: (-float(logits_np[i]), legal[i].key))
        a0 = legal[order[0]]

        # Auction / Double OR pure-policy profile -> return root policy top-1 immediately
        if (view.phase != Phase.PLAY or p.profile_id == "none" or p.max_worlds <= 0
                or (paths and not landlord_play)):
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
        preferred = ()
        if paths and not use_endgame:
            now = _ddz_search_cpp.steady_clock_ns()
            prior = SearchDecision(a0, "fallback_policy", False, 0, 0, 0,
                                   (now - t0_ns) / 1e6, (), beta_np, tau_b=p.tau_b)
            if now >= stop_dispatch_ns:
                return prior
            if on_progress:
                on_progress(prior)
            focus = phase_name(view)
            cand_width = (p.opening_width or p.root_width) if focus == "opening" else p.root_width
            partition = p.profile_id == "landlord5" and focus == "opening" and high_stakes(view)
            preferred = plan_indices(view, legal, order, cand_width, partition=partition)
            limit = p.max_worlds
        elif use_endgame:
            focus, cand_width, limit = "", len(legal), p.max_worlds
        else:
            focus, cand_width, limit = _rollout_budget(view, len(legal), p)
        sel = select_root_candidates(legal, logits_np, my_hand_size=my_hand_size, width=cand_width,
                                     preferred=preferred)

        local_rng = rng if rng is not None else np.random.default_rng()
        clock = _ddz_search_cpp.steady_clock_ns
        nodes = completed = batches = discarded = best = 0
        infos = tuple(CandidateScore(a, float(q), 0., 0., 0., 0.)
                      for a, q in zip(sel.actions, sel.prior_probs, strict=True))

        posterior = None

        def decision(mode):
            return SearchDecision(sel.actions[best], mode, best != 0, completed, batches, nodes,
                                  (clock() - t0_ns) / 1e6, infos, beta_np, discarded, p.tau_b, focus,
                                  posterior=posterior)

        if on_progress and (not paths or use_endgame):
            on_progress(decision("fallback_policy"))
        if clock() >= stop_dispatch_ns:
            return decision("fallback_policy")

        if self.opponent is not None:
            if not valid_belief:
                return decision("fallback_policy")
            try:
                posterior = infer_hands(self.opponent, view, beta_np, p.tau_b)
            except ValueError:
                # Inconsistent public counts cannot support a legal posterior.
                return decision("fallback_policy")

        if use_endgame:
            enum = enumerate_worlds(view, beta_np, max_worlds=p.max_worlds, tau_b=p.tau_b)
            if not enum.feasible or clock() >= stop_dispatch_ns:
                return decision("fallback_policy")
            if enum.complete and len(enum.worlds):
                # Extended endgames can contain a very expensive, unlikely deal.
                # Draw a complete IID batch before solving the remaining worlds.
                # Reuse its unique rows exactly once in the final expectation.
                probs = posterior.probabilities(enum.worlds) if posterior is not None else enum.probs
                remaining = np.arange(len(enum.worlds))
                pilot_size = min(p.batch_worlds, p.num_threads)
                if (p.adaptive_batches and view.public[23:26].sum() > p.endgame_cards
                        and len(remaining) > pilot_size):
                    draws = local_rng.choice(len(remaining), size=pilot_size, p=probs)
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
                    sel.actions, sel.prior_probs, sel.prior_logits, scores, probs)
                completed, batches = len(enum.worlds), batches + 1
                return decision("endgame_enum")

        if paths:
            return self._compare_paths(view, sel, beta_np, local_rng, t0_ns, stop_dispatch_ns,
                                       stop_wait_ns, use_endgame, on_progress, posterior)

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
            ok, scores, count = self._score_worlds(
                view, sel.matrix, samp.worlds, local_rng, stop_wait_ns, use_endgame)
            nodes += count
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
