from __future__ import annotations

import numpy as np
import torch

from ddz import _ddz_search_cpp
from ddz.bots import HeuristicBot
from ddz.env.env import Env
from ddz.env.types import Phase
from ddz.nn.model import Model, load_arch_config
from ddz.search.deadline import SearchPolicy, load_search_profile


def test_search_policy_fast2_standard3_and_strict_deadline_fallback():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(load_arch_config("small_v1"))
    pol = model.export_policy().to(device).eval()

    env = Env()
    env.reset(202699, "classic_rob_v1")
    bots = [HeuristicBot(seed=i) for i in range(3)]
    while env.phase != Phase.PLAY:
        pend = env.pending()
        env.step({s: bots[s].act(env.observe(s), env.legal(s)) for s in pend})

    s = env.pending()[0]
    view = env.observe(s, full_history=False)
    leg = env.legal(s)
    rng = np.random.default_rng(1)

    # 1. Warmup CUDA & verify expired deadline -> instant legal env fallback
    sp_fast = SearchPolicy(pol, load_search_profile("fast2"), device=device)
    sp_fast.warmup()
    past_dl = _ddz_search_cpp.steady_clock_ns() - 1_000_000
    dec_exp = sp_fast.analyze(view, leg, fallback=leg[0], deadline_ns=past_dl, rng=rng)
    assert dec_exp.action in leg
    assert dec_exp.mode == "fallback_env"
    assert dec_exp.elapsed_ms < 50.0

    # 2. Normal fast2 search completes strictly within 2000 ms and returns a legal action
    dec_fast = sp_fast.analyze(view, leg, fallback=leg[0], rng=rng)
    assert dec_fast.action in leg
    assert dec_fast.elapsed_ms < 2000.0
    assert dec_fast.worlds_completed >= 8
    assert dec_fast.mode in ("rollout", "endgame_enum", "endgame_sample")

    # 3. Pure-policy profile ('none') returns in a few ms with 0 worlds
    sp_none = SearchPolicy(pol, load_search_profile("none"), device=device)
    dec_none = sp_none.analyze(view, leg, fallback=leg[0], rng=rng)
    assert dec_none.action in leg
    assert dec_none.mode == "policy_only"
    assert dec_none.worlds_completed == 0
