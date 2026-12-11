from __future__ import annotations

import torch

from ddz.bots import HeuristicBot
from ddz.env.env import Env
from ddz.env.types import Action, ActionKind, Phase
from ddz.nn.history import GruFullHistory
from ddz.obs.encoder import Encoder, expand_hist


def test_incremental_gru_matches_full_replay_across_redeal_double_and_pass():
    """SPEC Section 3.3: online incremental GRU step must match full prefix replay across
    PASS, redeal reset, sealed DOUBLE 3-event reveal, and interleaved multi-table batch."""
    torch.manual_seed(2026)
    gru = GruFullHistory(hidden_dim=128).eval()
    enc = Encoder()

    # Run 2 interleaved games: game 0 starts with a forced redeal, game 1 normal
    envs = [Env(), Env()]
    envs[0].reset(101, "classic_rob_v1")
    envs[1].reset(202, "classic_rob_v1")
    bots = [HeuristicBot(seed=k) for k in range(3)]

    # Track per-(table, observer_seat) incremental GRU cache & processed hist_len
    caches = {}
    seen_len = {}
    for t in range(2):
        for s in range(3):
            caches[(t, s)] = gru.init_state(1, torch.device("cpu"), torch.float32)
            seen_len[(t, s)] = 0

    forced_no_calls_t0 = 3

    with torch.inference_mode():
        for ply in range(60):
            active = [t for t in range(2) if envs[t].pending()]
            if not active:
                break
            for t in active:
                env = envs[t]
                pend = env.pending()

                # Check incremental vs full replay for EVERY seat before stepping
                for obs_seat in range(3):
                    view = env.observe(obs_seat, full_history=True)
                    obs = enc.actor([view], full_history=True)
                    h_feat = expand_hist(obs.hist, obs.mask, dtype=torch.float32)
                    full_vec = gru(h_feat, obs.mask)

                    # Feed newly observed events incrementally
                    cur_len = view.hist_len
                    st = caches[(t, obs_seat)]
                    if cur_len < seen_len[(t, obs_seat)]:
                        # Redeal happened -> reset cache!
                        st = gru.init_state(1, torch.device("cpu"), torch.float32)
                        seen_len[(t, obs_seat)] = 0
                    for idx in range(seen_len[(t, obs_seat)], cur_len):
                        ev_feat = h_feat[:, idx, :]  # [1, 57]
                        st, _ = gru.step(st, ev_feat)
                    caches[(t, obs_seat)] = st
                    seen_len[(t, obs_seat)] = cur_len

                    inc_vec = gru.summarize(st)
                    assert torch.allclose(inc_vec, full_vec, atol=1e-5), (
                        f"Mismatch at table={t} ply={ply} seat={obs_seat} len={cur_len} "
                        f"max_diff={(inc_vec - full_vec).abs().max().item()}"
                    )

                # Advance environment
                choices = {}
                for s in pend:
                    if t == 0 and forced_no_calls_t0 > 0 and env.phase == Phase.CALL:
                        choices[s] = Action.simple(ActionKind.NO_CALL)
                        forced_no_calls_t0 -= 1
                    else:
                        choices[s] = bots[s].act(env.observe(s), env.legal(s))
                res = env.step(choices)
                if res.redealt:
                    for obs_seat in range(3):
                        caches[(t, obs_seat)] = gru.init_state(1, torch.device("cpu"), torch.float32)
                        seen_len[(t, obs_seat)] = 0
