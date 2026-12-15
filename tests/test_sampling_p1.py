from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.bench_sampler import _decision_sample, _decision_summary, _log_probs, profile_stream
from ddz.nn.history import GruFullHistory
from ddz.nn.model import Model, load_arch_config
from ddz.train.collector import Collector
from ddz.train.sampling import bucket_shape


def policy(device="cpu", gru=True):
    cfg = load_arch_config("small_v1")
    if gru:
        cfg = replace(cfg, history_id="gru64_full")
    return Model(cfg).export_policy().to(device).eval().requires_grad_(False)


def plan(n=13):
    return [_ddz_cpp.EpisodeSpec(j, 9200+j, "classic_rob_v1" if j % 3 else "dz_fixed_v1",
                                 ([0, 1, 0], [1, 0, 2], [0, 0, 0])[j % 3]) for j in range(n)]


def test_sampler_entropy_excludes_forced_moves_and_preserves_seat_orientation():
    public = np.zeros((7, 109), np.uint8)
    public[np.arange(7), [0, 1, 2, 3, 3, 3, 3]] = 1
    public[np.arange(3, 7), [15, 17, 16, 17]] = 1
    lengths = np.array([2, 2, 2, 3, 1, 1, 2])
    offsets = np.r_[0, lengths.cumsum()]
    x = np.zeros(offsets[-1])
    x[:2] = [-10000, 10000]
    assert _log_probs(x, offsets[:-1], lengths)[0] == -20000
    stats = _decision_summary([_decision_sample(dict(public=public, offsets=offsets), x)])
    assert stats["call"]["nonforced_entropy_nats"] == 0
    assert stats["landlord"]["nonforced_entropy_nats"] == pytest.approx(np.log(3))
    assert stats["farmer_up"]["nonforced_entropy_nats"] is None
    assert stats["farmer_down"]["nonforced_entropy_nats"] == pytest.approx(np.log(2))
    assert stats["farmer_down"]["forced_rate"] == .5
    assert stats["all"]["rows"] == 7 and stats["all"]["forced"] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_separate_stream_profile():
    old = torch.get_float32_matmul_precision()
    try:
        def make(name, cls):
            return cls(1, 4, False, "cuda", use_bf16=False)
        report = profile_stream(plan(4), [policy("cuda") for _ in range(3)], make, ["full"])["full"]
        assert report["policy_batches"] == report["infer_batches"]
        assert report["stream_ms"] > 0 and report["num_episodes"] == 4
    finally:
        torch.set_float32_matmul_precision(old)


def test_advance_uneven_suffixes_and_empty_chunks():
    torch.manual_seed(220)
    h = GruFullHistory(24)
    state = h.init_state(4, torch.device("cpu"), torch.float32)
    collected = [[] for _ in range(4)]
    for sizes in ([0, 0, 0, 0], [0, 1, 7, 2], [5, 3, 0, 9], [0, 2, 11, 0]):
        feat = torch.randn(4, max(sizes), 57)
        mask = torch.arange(max(sizes))[None] < torch.tensor(sizes)[:, None]
        state = h.advance(state, feat, mask)
        for i, size in enumerate(sizes):
            collected[i].extend(feat[i, :size])
            full = torch.stack(collected[i]) if collected[i] else feat[i, :0]
            expected = h(full[None], torch.ones(1, len(full), dtype=torch.bool))
            torch.testing.assert_close(h.summarize(state)[i], expected[0], rtol=1e-5, atol=1e-6)
            assert state.count[i] == len(full)


@pytest.mark.parametrize("defer", [False, True])
def test_public_suffix_rotation_across_redeal_doubles_passes_and_refills(defer):
    pools = [_ddz_cpp.EnvPool(2, 1, False) for _ in range(2)]
    # Both initial slots decline the first three calls and then all call/rob.
    specs = [_ddz_cpp.EpisodeSpec(i, 45+i, "classic_rob_v1", [i%2, (i+1)%2, 0]) for i in range(7)]
    pools[0].reset_generation(specs)
    pools[1].reset_generation(specs, incremental=True, defer_forced=defer)
    rng = np.random.default_rng(1234)
    checked = {"double": 0, "deferred": 0, "long": 0, "forced": 0}
    turn = 0
    while not pools[0].is_done():
        base, inc = [p.gather_batches(True, 16) for p in pools]
        actions = []
        for b, delta in zip(base, inc, strict=True):
            for key in ("cards", "public", "legal_rec", "offsets", "seats", "slot_ids", "policy_id"):
                np.testing.assert_array_equal(b[key], delta[key])
            picks = []
            for i, n in enumerate(np.diff(b["offsets"])):
                h = b["hist"][i, b["mask"][i]]
                tail = delta["hist"][i, delta["mask"][i]]
                start = delta["hist_start"][i]
                checked["forced"] += int(n == 1)
                if defer and n == 1:
                    assert len(tail) == 0
                    checked["deferred"] += 1
                else:
                    np.testing.assert_array_equal(tail, h[start:])
                    checked["long"] += int(len(tail) > 5)
                if turn == 3:
                    assert start == len(h) == 0
                phase = b["public"][i, :4].argmax()
                if phase == 2:
                    checked["double"] += 1
                    assert np.all(h[:, 15] < 19)
                picks.append(0 if turn < 3 else (1 if phase < 3 else rng.integers(n)))
            actions.append((b["slot_ids"], b["seats"], np.asarray(picks, np.int32),
                            np.zeros(len(picks), np.float32)))
        for pool in pools:
            pool.step_batches(*(np.concatenate(xs) for xs in zip(*actions, strict=True)))
        turn += 1
        assert turn < 1000
    assert checked["double"] == 3 * len(specs)
    assert checked["forced"] > 0 and (checked["deferred"] > 0) == defer
    if defer:
        assert checked["long"] > 0
    ref, got = [p.build_train_batch(True, 16, True) for p in pools]
    assert ref["total_redeals"] == 2
    for key in ref:
        np.testing.assert_array_equal(ref[key], got[key])
    assert pools[0].episode_results() == pools[1].episode_results()


@pytest.mark.parametrize("gru,skip", [(True, True), (True, False), (False, True)])
def test_compaction_preserves_rng_and_all_training_rows(gru, skip):
    torch.manual_seed(431)
    pol = {i: policy(gru=gru) for i in range(3)}
    caps = dict(infer_max_states=4, infer_max_actions=30)
    base = Collector(2, 4, False, "cpu", seed=1801, **caps)
    fast = Collector(2, 4, False, "cpu", seed=1801, incremental_gru=gru, skip_forced=skip, **caps)
    ref, refstats = base.collect(plan(), pol, full_history=gru)
    got, stats = fast.collect(plan(), pol, full_history=gru)
    assert torch.equal(base.sample_gen.get_state(), fast.sample_gen.get_state())
    assert stats.forced_train_rows == refstats.forced_train_rows > 0
    assert stats.network_decisions == stats.total_decisions_all_seats - (stats.forced_decisions if skip else 0)
    forced = got.offsets.diff() == 1
    assert not got.picks[forced].any() and not got.old_logp[forced].any()
    for key, value in vars(ref).items():
        if key == "old_logp":
            torch.testing.assert_close(value, got.old_logp, atol=1e-5, rtol=1e-5)
        elif isinstance(value, torch.Tensor):
            assert torch.equal(value, getattr(got, key)), key
        else:
            assert value == getattr(got, key)
    assert base.pool.episode_results() == fast.pool.episode_results()
    assert not fast._histories


def test_invalid_acceleration_configuration_and_padded_csr():
    c = Collector(1, 1, False, "cpu", incremental_gru=True)
    with pytest.raises(ValueError, match="GRU"):
        c.collect(plan(1), {0: policy(gru=False)}, full_history=False)
    with pytest.raises(ValueError, match="CUDA"):
        c.configure_sampling(dict(incremental_gru=True, cuda_graphs=True, skip_forced=False), True)
    with pytest.raises(ValueError):
        Collector(1, 1, False, "cpu", infer_max_states=0)
    for n, a, h in ((1, 1, 3), (63, 511, 4), (64, 512, 4), (23, 1600, 6), (690, 9000, 8)):
        rows, total, cap = bucket_shape(n, a, h)
        assert rows > n and total - a >= rows - n and cap >= h
    assert bucket_shape(10, 20, 19) is None
    assert bucket_shape(5, 40000, 4) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("skip", [True, False])
def test_graphs_do_not_reuse_old_weights_or_state(skip):
    old = torch.get_float32_matmul_precision()
    try:
        torch.manual_seed(47)
        ref = Collector(2, 8, False, "cuda", use_bf16=False, infer_max_states=7)
        fast = Collector(2, 8, False, "cuda", use_bf16=False, incremental_gru=True,
                         cuda_graphs=True, skip_forced=skip, infer_max_states=7)
        torch.set_float32_matmul_precision("highest")
        for _ in range(2):
            pol = {i: policy("cuda") for i in range(3)}
            expected, _ = ref.collect(plan(19), pol)
            actual, stats = fast.collect(plan(19), pol)
            assert stats.graph_batches > 0
            assert ref.pool.episode_results() == fast.pool.episode_results()
            assert torch.equal(ref.sample_gen.get_state(), fast.sample_gen.get_state())
            torch.testing.assert_close(expected.old_logp, actual.old_logp, rtol=1e-4, atol=1e-4)
    finally:
        torch.set_float32_matmul_precision(old)
