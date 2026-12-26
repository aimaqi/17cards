from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.arena import main, read_seed_file, verify
from ddz.cli.check_finishes import audit
from ddz.cli.compare_arena import compare, shared_roles
from ddz.env.env import Env
from ddz.nn.model import Model, load_arch_config
from ddz.train import arena
from ddz.train.checkpoint import save_policy_only
from ddz.train.faults import LivenessFault


def test_seed_pairing_statistics_and_control_exclusion():
    seed = arena.DEV_BASE
    rows = []
    for j, pid, lineup in arena.lineups(seed, "shared"):
        rewards = [1, 1, 1]
        if j >= 0:
            rewards[j] = 4 if pid == 0 else -2
        rows.append(dict(seed=seed, rule_id="classic_rob_v1", focal_seat=j, focal_policy=pid,
                         seat_policy=lineup, reward=rewards, landlord=2, redeals=0, liveness_fault=False))
    assert arena.paired_score(rows, "shared") == 3
    with pytest.raises(ValueError):
        arena.paired_score(rows[:-1], "shared")
    with pytest.raises(ValueError):
        arena.paired_score(rows[::-1], "shared")
    stats = arena.statistics([3, -1, 0, 2], 1000)
    assert stats["mean_diff"] == 1 and stats["half_means"] == [1, 1]
    assert stats == arena.statistics([3, -1, 0, 2], 1000)


def test_shared_role_changes_rotate_landlord_and_average_both_farmers(tmp_path):
    with (tmp_path / 'matches.jsonl').open('w') as f:
        for j in range(3):
            seed = arena.DEV_BASE + j
            tables = []
            for seat, pid, _ in arena.lineups(seed, 'shared'):
                reward = [4, -1, -3]
                if pid == 1 and seat == j:
                    reward = [-6, 2, 4]
                if pid == 0:
                    reward = [2, 1, -3]
                tables.append(dict(landlord=j, focal_seat=seat, focal_policy=pid,
                                   reward=np.roll(reward, j).tolist(), picks=[0]))
            print(json.dumps(dict(tables=tables)), file=f)
    scores, controls, moves = shared_roles(tmp_path)
    expected = dict(landlord=-2, farmer_down=2, farmer_up=0, per_farmer_pair=5, pair_raw=3, pair_win_pp=100)
    assert {k: v.tolist() for k, v in scores.items()} == {k: [v]*3 for k, v in expected.items()}
    path = tmp_path / 'matches.jsonl'
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]['tables'][-1]['picks'] = [1]
    path.write_text(''.join(json.dumps(row) + '\n' for row in records))
    _, check, other = shared_roles(tmp_path)
    assert controls == check and moves != other
    records[0]['tables'][-1]['reward'] = [-4, 1, 3]
    path.write_text(''.join(json.dumps(row) + '\n' for row in records))
    assert shared_roles(tmp_path)[1] != controls


@pytest.mark.parametrize("mode", ["free", "shared", "fixed", "bid"])
def test_same_model_and_replay(tmp_path, mode):
    model = Model(load_arch_config("small_v1"))
    # Force CALL to avoid accidental 64-redeal faults with random policy weights.
    model.bid_head.zero_init_output()
    with torch.no_grad():
        model.bid_head.fc2.bias[1] = 10
    path = tmp_path / "test_policy.pt"
    save_policy_only(path, model.export_policy(), "classic_rob_v1", 42, 99)
    folder = tmp_path / "result"
    main(["--a", str(path), "--b", str(path), "--out", str(folder), "--mode", mode,
          "--device", "cpu", "--threads", "2", "--num-seeds", "3", "--batch-seeds", "2"])
    meta = json.loads((folder / "summary.json").read_text())
    assert meta["valid"] and meta["tables"] == arena.TABLES[mode] * 3
    assert meta["arena_version"] == 2
    assert meta["scores"]["ci95"] == [0.0, 0.0]
    assert not any(meta["scores"]["single_seat_vs_all_b"].values())
    assert bool(meta["seat_changes"]) == (mode in arena.CONTROLS)
    assert all(s["ci95"] == [0.0, 0.0] for s in meta["seat_changes"].values())
    verify(folder)
    if mode == "free":
        path = tmp_path / "unrelated_seeds.txt"
        path.write_text(f"{3 * 2**62}\n")
        with pytest.raises(ValueError, match="committed holdout"):
            verify(folder, seed_file=path, expected_sha256=sha256(path.read_bytes()).hexdigest())
    first = json.loads((folder / "matches.jsonl").read_text().splitlines()[0])["tables"][0]
    for k in ("robs", "bombs", "rockets", "redeals", "spring", "calls", "declines"):
        changed = list(first[k]) if isinstance(first[k], list) else first[k] + 1
        if isinstance(changed, list):
            changed[0] += 1
        with pytest.raises(ValueError, match=k):
            arena.replay({**first, k: changed})
    with (folder / "matches.jsonl").open("a") as f:
        f.write("x")
    with pytest.raises(ValueError, match="digest"):
        verify(folder)


def test_compare_arena_matches_seed_groups_and_frozen_protocol(tmp_path):
    model = Model(load_arch_config("small_v1"))
    policy = tmp_path / "test_policy.pt"
    save_policy_only(policy, model.export_policy(), "classic_rob_v1", 42, 99)
    baseline, candidate, other = [tmp_path / name for name in ("base", "candidate", "other")]
    for folder, offset in ((baseline, 0), (candidate, 0), (other, 1)):
        main(["--a", str(policy), "--b", str(policy), "--mode", "fixed", "--out", str(folder),
              "--device", "cpu", "--threads", "1", "--num-seeds", "4", "--resamples", "100",
              "--offset", str(offset)])
    stats = compare(baseline, [candidate], 100, replay=True)["comparisons"][0]["paired_change"]
    assert stats["mean_diff"] == 0 and stats["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="seeds"):
        compare(baseline, [other], 100)
    summary = candidate / "summary.json"
    meta = json.loads(summary.read_text())
    for key in ("engine_sha256", "bid_controller", "precision", "B"):
        wrong = {"sha256": "different"} if key == "B" else "different"
        summary.write_text(json.dumps({**meta, key: wrong}))
        with pytest.raises(ValueError, match=f"Different {key}"):
            compare(baseline, [candidate], 100)
    summary.write_text(json.dumps({**meta, "paired_result": "A"}))
    with pytest.raises(ValueError, match="Paired result"):
        verify(candidate)


def test_finish_guard_identified_separately_from_raw_policy(tmp_path):
    policy = tmp_path / "p.pt"
    model = Model(load_arch_config("small_v1"))
    save_policy_only(policy, model.export_policy(), "classic_rob_v1", 1, 2000)
    folder = tmp_path / "guard"
    main(["--a", str(policy), "--b", str(policy), "--out", str(folder), "--mode", "fixed",
          "--threads", "1", "--device", "cpu", "--num-seeds", "8", "--resamples", "100",
          "--finish-guard"])
    meta = json.loads((folder / "summary.json").read_text())
    assert "finish_guard_sha256" in meta["A"] and "finish_guard_sha256" not in meta["B"]
    assert audit(folder)["counts"]["provable_deferrals"] == 0
    verify(folder)


def test_arena_fault_replay(monkeypatch):
    policy = Model(load_arch_config("small_v1")).export_policy()
    monkeypatch.setattr(arena, "greedy", lambda _, b, *args: np.zeros(len(b["seats"]), dtype=np.int32))
    with pytest.raises(LivenessFault) as err:
        arena.play_batch(_ddz_cpp.EnvPool(2, 3, False), (policy, policy),
                         [arena.DEV_BASE], "free", torch.device("cpu"), False)
    assert len(err.value.rows) == 6
    arena.replay(err.value.rows[0])


def test_replay_checks_fixed_stage_choices_against_own_hand():
    env = Env()
    seat, = env.reset(arena.DEV_BASE, "classic_rob_v1")
    hand = env.hand_of(seat)
    strength = int(hand[12]) + 2 * int(hand[13]) + 3 * int(hand[14]) + 2 * int((hand == 4).sum())
    wrong = int(strength < 4)
    with pytest.raises(ValueError, match="Fixed stage controller"):
        arena.play_indices(arena.DEV_BASE, "classic_rob_v1", [wrong], fixed_bidders=(seat,))


def test_holdout_space_and_commitment(tmp_path):
    path = tmp_path / "seeds.txt"
    for seeds in ([arena.DEV_BASE], [2**64], [2**64-1]*2, [2**64-1, 3*2**62]):
        raw = "".join(f"{s}\n" for s in seeds).encode()
        path.write_bytes(raw)
        digest = sha256(raw).hexdigest()
        with pytest.raises(ValueError, match="SHA-256"):
            read_seed_file(path, "0" * 64)
        if len(set(seeds)) == 2:
            assert read_seed_file(path, digest) == seeds
        else:
            with pytest.raises(ValueError, match="distinct"):
                read_seed_file(path, digest)
