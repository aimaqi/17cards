from __future__ import annotations

import torch

from ddz.bots import HeuristicBot
from ddz.env.env import Env
from ddz.env.replay import EpisodeLog, StepRecord, legal_digest, replay_episode
from ddz.env.types import Action, ActionKind
from ddz.nn.model import Model, load_arch_config
from ddz.obs.encoder import Encoder


def test_exact_parameter_counts_and_zero_initial_critic():
    # Verify SPEC v1.2 Section 3 exact parameter counts to the single integer!
    m_large = Model(load_arch_config("large_v1"))
    p_large = m_large.count_parameters()
    assert p_large["history"] == 106_496
    assert p_large["trunk"] == 2_346_496
    assert p_large["play_head"] == 40_512 + 9_281
    assert p_large["bid_head"] == 66_438
    assert p_large["belief_head"] == 107_181
    assert p_large["critic_head"] == 334_677
    assert p_large["deploy"] == 2_676_404
    assert p_large["total"] == 3_011_081

    m_small = Model(load_arch_config("small_v1"))
    p_small = m_small.count_parameters()
    assert p_small["history"] == 28_416
    assert p_small["trunk"] == 352_000
    assert p_small["play_head"] == 24_128 + 4_641
    assert p_small["bid_head"] == 16_838
    assert p_small["belief_head"] == 29_037
    assert p_small["critic_head"] == 74_389
    assert p_small["deploy"] == 455_060
    assert p_small["total"] == 529_449

    # Verify initial Critic expectation V == 0.0 (symmetric prior bias + zero output layer)
    env = Env()
    env.reset(1234, "classic_rob_v1")
    s = env.pending()[0]
    enc = Encoder()
    obs = enc.actor([env.observe(s)])
    priv = enc.critic([env.training_state(s)])
    with torch.inference_mode():
        h = m_large.encode(obs)
        logp, val = m_large.value(h, priv, score_scale=16.0)
    assert logp.shape == (1, 85)
    assert abs(val[0].item()) < 1e-6


def test_deterministic_replay_and_redeal_zero_bootstrap():
    # Force 1 redeal (3x NO_CALL), then finish deal 2 with HeuristicBot
    env = Env()
    seed = 202601
    env.reset(seed, "classic_rob_v1")
    bots = [HeuristicBot(seed=i) for i in range(3)]
    log = EpisodeLog(episode_id=1, seed=seed, rule_id="classic_rob_v1")

    forced_no_calls = 3
    while True:
        pend = env.pending()
        if not pend:
            break
        choices = {}
        picks = []
        digests = []
        logps = []
        for s in pend:
            leg = env.legal(s)
            if forced_no_calls > 0:
                act = Action.simple(ActionKind.NO_CALL)
                forced_no_calls -= 1
            else:
                act = bots[s].act(env.observe(s), leg)
            idx = leg.index(act)
            choices[s] = act
            picks.append((s, idx))
            digests.append((s, legal_digest(leg)))
            logps.append((s, -0.5))
        log.steps.append(
            StepRecord(
                choices=tuple((s, choices[s]) for s in pend),
                pick_indices=tuple(picks),
                legal_digests=tuple(digests),
                behavior_logp=tuple(logps),
                redeal_idx=env.redeal_count,
            )
        )
        res = env.step(choices)
        if res.done:
            log.final_reward = tuple(int(x) for x in res.reward.tolist())
            break

    # 1. zero_bootstrap mode: the 3 NO_CALL rows from deal 0 must get target == 0!
    rows_zb = replay_episode(log, redeal_target="zero_bootstrap")
    deal0_rows = [r for r in rows_zb if r.redeal_idx == 0]
    deal1_rows = [r for r in rows_zb if r.redeal_idx == 1]
    assert len(deal0_rows) == 3
    assert all(r.target == 0 for r in deal0_rows)
    assert len(deal1_rows) > 0
    assert all(r.target == log.final_reward[r.seat] for r in deal1_rows)

    # 2. match_return mode: deal 0 rows get final match reward
    rows_mr = replay_episode(log, redeal_target="match_return")
    assert all(r.target == log.final_reward[r.seat] for r in rows_mr)
