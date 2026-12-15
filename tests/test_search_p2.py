from dataclasses import replace
from queue import Queue
import time

import numpy as np
import pytest
import torch

from ddz import _ddz_search_cpp as engine
from ddz.bots import HeuristicBot
from ddz.env.env import Env
from ddz.env.types import Action, ActionKind, Phase
from ddz.nn.model import Model, load_arch_config
from ddz.search import deadline
from ddz.search.deadline import SearchDecision, SearchPolicy, load_search_profile
from ddz.search.endgame import solve_endgame_batch
from ddz.search.rollout import run_rollout_batch
from ddz.search.sampler import EnumeratedWorlds, sample_worlds
from ddz.search.watchdog import TimedSearch


def opening(seed=42):
    env = Env()
    env.reset(seed, 'classic_rob_v1')
    while env.phase != Phase.PLAY:
        env.step({s: env.legal(s)[-1] for s in env.pending()})
    s, = env.pending()
    return env, env.observe(s), env.legal(s)


def search():
    return SearchPolicy(Model(load_arch_config('small_v1')).export_policy(),
                        load_search_profile('adaptive3'), device='cpu')


def test_profile_knobs_and_validation():
    p = load_search_profile('adaptive3')
    assert p.tau_b == .9 and p.kappa == .5 and p.adaptive_batches
    assert replace(p, tau_b=1.).profile_hash() != p.profile_hash()
    for opts in [dict(tau_b=0.), dict(batch_worlds=0), dict(num_threads=0),
                 dict(stop_wait_ms=3300), dict(rollout_temperature=float('nan'))]:
        with pytest.raises(ValueError):
            replace(p, **opts)


def test_partial_batch_does_not_change_completed_decision(monkeypatch):
    _, view, legal = opening()
    sp = search()
    sp.profile = replace(sp.profile, batch_worlds=4, max_worlds=7)
    calls, progress = [], []

    def simulate(view, candidates, worlds, *args, **kwargs):
        calls.append(len(worlds))
        raw = np.ones((len(worlds), len(candidates)))
        raw[:, 1] = 5
        if len(calls) == 2:
            raw[:, 0] = 100
            return False, raw
        return True, raw

    monkeypatch.setattr(deadline, 'run_rollout_batch', simulate)
    out = sp.analyze(view, legal, on_progress=progress.append)
    assert calls == [4, 3]
    assert out.mode == 'rollout' and out.worlds_completed == 4
    assert out.discarded_batches == 1 and out.batches_completed == 1
    assert out.action == progress[1].action != progress[0].action
    assert progress[0].mode == 'fallback_policy'
    complete = sp.analyze(view, legal)
    assert complete.worlds_completed == 7


def test_expired_and_nonfinite_root_returns_legal_action(monkeypatch):
    _, view, legal = opening()
    sp = search()
    bad = Action.simple(ActionKind.CALL)
    assert sp.analyze(view, legal, fallback=bad, deadline_ns=0).action == legal[0]
    monkeypatch.setattr(sp, '_root_forward', lambda *a: (np.full(len(legal), np.nan), None))
    d = sp.analyze(view, legal, fallback=legal[-1])
    assert d.action == legal[-1] and d.mode == 'fallback_env'


def test_solver_uses_only_complete_worlds_and_honors_expired_deadline():
    env, _, _ = opening(0)
    bot = HeuristicBot(seed=2)
    while True:
        seat, = env.pending()
        view, legal = env.observe(seat), env.legal(seat)
        if view.public[23:26].sum() <= 14 and len(legal) > 1:
            break
        assert not env.step({seat: bot.act(view, legal)}).done
    candidates = np.stack([a.to_numpy() for a in legal])
    worlds = sample_worlds(view, np.zeros((15,3)), 8, seed=18).worlds
    assert not solve_endgame_batch(view, candidates, worlds, 0, 1)[0]
    end = engine.steady_clock_ns() + 5_000_000_000
    ok, together, _ = solve_endgame_batch(view, candidates, worlds, end, 1)
    assert ok
    for i, world in enumerate(worlds):
        ok, alone, _ = solve_endgame_batch(view, candidates, world[None], end, 1)
        assert ok
        np.testing.assert_array_equal(together[i], alone[0])


def test_gru_rollout_matches_full_replay_across_observers_and_microbatches():
    torch.manual_seed(2)
    env, _, _ = opening(0)
    bot = HeuristicBot(seed=33)
    for _ in range(7):
        seat, = env.pending()
        env.step({seat: bot.act(env.observe(seat), env.legal(seat))})
    seat, = env.pending()
    view, legal = env.observe(seat), env.legal(seat)
    pol = Model(load_arch_config('large_v1')).export_policy().eval()
    candidates = np.stack([a.to_numpy() for a in legal[:3]])
    worlds = sample_worlds(view, np.zeros((15,3)), 3, seed=32).worlds
    result = []
    for cache in (False, True):
        done, scores = run_rollout_batch(
            view, candidates, worlds, pol, torch.device('cpu'), 789,
            engine.steady_clock_ns() + 15_000_000_000, num_threads=1,
            incremental_gru=cache, max_states_per_forward=2)
        assert done and np.all(scores != 0)
        result.append(scores)
    np.testing.assert_array_equal(*result)


def test_watchdog_drops_stale_response_and_keeps_last_complete_batch():
    _, view, legal = opening()
    # A stalled worker never produces 'done' for this request.
    timed = object.__new__(TimedSearch)
    timed.profile = load_search_profile('adaptive3')
    timed.sequence = 1
    timed.error = None
    timed.process = object()
    timed.requests, timed.inbox = Queue(), Queue()
    prior = SearchDecision(legal[0], 'fallback_policy', False, 0, 0, 0, 0., ())
    last = replace(prior, action=legal[-1], mode='rollout', worlds_completed=32, batches_completed=1)
    timed.inbox.put((2, 'partial', prior))
    timed.inbox.put((2, 'partial', last))
    timed.inbox.put((1, 'done', prior))
    start = time.perf_counter()
    d = timed.analyze(view, legal, deadline_ns=engine.steady_clock_ns()+60_000_000)
    assert time.perf_counter() - start < .25
    assert d.action == legal[-1] and d.worlds_completed == 32 and d.discarded_batches == 1


def test_real_worker_recovers_after_expired_request():
    _, view, legal = opening()
    sp = search()
    with TimedSearch(sp.policy, replace(sp.profile, max_worlds=0), 'cpu') as timed:
        d = timed.analyze(view, legal, fallback=legal[-1], deadline_ns=0)
        assert d.mode == 'fallback_env' and d.action == legal[-1]
        next_result = timed.analyze(view, legal)
        assert next_result.mode == 'policy_only' and next_result.action in legal
        assert timed.error is None


def test_exact_enum_aborts_as_a_whole(monkeypatch):
    env, _, _ = opening(0)
    bot = HeuristicBot(seed=2)
    while True:
        seat, = env.pending()
        view, legal = env.observe(seat), env.legal(seat)
        if view.public[23:26].sum() <= 14 and len(legal) > 1:
            break
        env.step({seat: bot.act(view, legal)})
    sp = search()
    def abort(view, candidates, worlds, *args, **kwargs):
        # Even a very strong partial result must not be used.
        scores = np.zeros((len(worlds), len(candidates)))
        scores[:, 1] = 100
        return False, scores, 15
    monkeypatch.setattr(deadline, 'solve_endgame_batch', abort)
    d = sp.analyze(view, legal)
    assert d.mode == 'fallback_policy' and d.worlds_completed == 0 and not d.switched_from_prior
    assert d.nodes_searched == 15 and d.discarded_batches == 1


@pytest.mark.parametrize('timeout', [True, False])
def test_extended_endgame_reuses_pilot_without_biasing_enumeration(monkeypatch, timeout):
    _, view, legal = opening()
    sp = search()
    worlds = np.zeros((10, 3, 15), dtype=np.uint8)
    worlds[:, 0, 0] = np.arange(10)
    probs = np.array([.91] + [.01] * 9)
    enum = EnumeratedWorlds(True, True, False, 0., worlds, probs)
    monkeypatch.setattr(deadline, 'should_use_endgame', lambda *a, **kw: True)
    monkeypatch.setattr(deadline, 'enumerate_worlds', lambda *a, **kw: enum)
    solved, progress = [], []

    def solve(view, candidates, worlds, *args, **kwargs):
        ids = worlds[:, 0, 0]
        solved.extend(ids.tolist())
        scores = np.zeros((len(worlds), len(candidates)))
        scores[:, 1] = np.where(ids == 0, 1, -20)
        return not (timeout and len(solved) == 10), scores, 1

    monkeypatch.setattr(deadline, 'solve_endgame_batch', solve)
    # Seed 2 samples only the common world in the pilot.
    d = sp.analyze(view, legal, rng=np.random.default_rng(2), on_progress=progress.append)
    assert sorted(solved) == list(range(10))
    pilot = progress[-1]
    assert pilot.mode == 'endgame_sample' and pilot.worlds_completed == 8
    assert pilot.switched_from_prior
    if timeout:
        assert d.action == pilot.action and d.mode == pilot.mode and d.discarded_batches == 1
    else:
        assert d.mode == 'endgame_enum' and d.worlds_completed == 10
        assert d.candidates[1].mean_score == pytest.approx(-.89)
        assert not d.switched_from_prior


def test_simulated_views_identical_to_native_play_in_three_rotations():
    env, view, legal = opening(3)
    # Training labels reconstruct one known world only for this parity test.
    world = env.training_state(view.seat).private[None]
    sim = engine.BatchedRollout(1)
    sim.init(view.seat, view.cards, view.public, view.hist, view.mask,
             legal[0].to_numpy()[None], world, 77)
    result = env.step({view.seat: legal[0]})
    bot = HeuristicBot(seed=4)
    plies = 0
    while not result.done:
        seat, = env.pending()
        obs, moves = env.observe(seat), env.legal(seat)
        batch = sim.gather(True, 16)
        for key in ('cards', 'public', 'hist', 'mask'):
            expected = getattr(obs, key)
            if key in ('hist', 'mask'):
                expected = expected[:obs.hist_len]
            np.testing.assert_array_equal(batch[key][0], expected)
        np.testing.assert_array_equal(batch['legal_rec'], np.stack([a.to_numpy() for a in moves]))
        if plies >= 3:
            np.testing.assert_array_equal(sim.gather(False, 3)['hist'][0], obs.hist[obs.hist_len-3:obs.hist_len])
        move = bot.act(obs, moves)
        result = env.step({seat: move})
        sim.step(batch['traj_ids'], np.array([moves.index(move)], np.int32))
        plies += 1
    assert plies > 6 and sim.all_done()
    assert int(sim.root_scores()[0, 0]) == int(result.reward[view.seat])


def test_kappa_dampens_a_single_outlier():
    _, _, moves = opening()
    scores = np.array([[0, 11], [0, -2], [0, -2], [0, -2]])
    args = (moves[:2], np.array([.6, .4]), np.array([2., 1.]), scores)
    assert deadline._select_by_paired_diff(*args, 0.)[0] == 1
    assert deadline._select_by_paired_diff(*args, .5)[0] == 0


def test_belief_metrics_and_frozen_control_scoring():
    from ddz.cli.bench_search import belief_metrics
    from ddz.cli.search_arena import summarize
    assert belief_metrics([np.array([[0., 1.], [0., 1.]])]) == dict(brier=0., ece=0.)
    def table(focal):
        return dict(seed=1, landlord=0, robs=0, redeals=0, focal=focal, reward=[2, -1, -1],
                    decisions=[dict(legal=3, ms=7., switched=False, mode='rollout', discarded=0)])
    one = [table(i) for i in (-1, 0, 1, 2)]
    groups = [one, [dict(row, seed=2) for row in one]]
    assert summarize(groups, 3000)['net']['mean_diff'] == 0.
    groups[0][1]['reward'] = [8, -4, -4]
    assert summarize(groups, 3000)['net']['mean_diff'] == 1.
    with pytest.raises(ValueError):
        summarize([one[:-1]], 3000)
