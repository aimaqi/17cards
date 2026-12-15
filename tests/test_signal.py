from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from ddz.cli.check_signal import main, summarize
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import DEV_BASE
from ddz.train.checkpoint import save_checkpoint
from ddz.train.collector import Collector
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner, LearnerConfig


def test_signal_partitions_and_ppo_accounting():
    # stage, public power, legal count, scaled return minus scaled value, log ratio, entropy
    rows = np.array([[0, 0, 2, 1, np.log(1.25), .5],
                     [3, 1, 1, -1, 0, 0],
                     [4, 1, 3, 0, 0, 1],
                     [5, 4, 1, 0, 0, 0]])
    report = summarize([rows[:2], rows[2:]], 16, .15)
    all_rows = report["all"]
    assert all_rows["raw_adv_var"] == .5
    assert all_rows["value_rmse_points"] == pytest.approx(16 * np.sqrt(.5))
    assert all_rows["pre_update_kl"] == pytest.approx((.25 - np.log(1.25)) / 4)
    assert all_rows["ppo_clip_fraction"] == .25
    assert all_rows["nonforced_normalized_entropy"] == .75
    assert report["by_stage"]["landlord"]["nonforced_normalized_entropy"] is None
    assert report["by_stage"]["farmer_up"]["forced"] == 1
    assert report["by_public_multiplier"]["2"]["squared_error_share"] == .5
    assert report["by_public_multiplier"]["16"]["rows"] == 1
    rows[1, 4] = 1.
    with pytest.raises(ValueError, match="forced"):
        summarize([rows], 16, .15)
    rows[1, 4] = np.nan
    with pytest.raises(FloatingPointError):
        summarize([rows], 16, .15)


def test_signal_replays_frozen_weights_on_development_deals(tmp_path):
    torch.manual_seed(36)
    learner = Learner(Model(load_arch_config("small_v1")), LearnerConfig(), "cpu")
    league = LeaguePool("cpu")
    for generation in (50, 100):
        league.add_anchor(learner.publish(), generation)
    ckpt, out = tmp_path / "ckpt.pt", tmp_path / "results.json"
    save_checkpoint(ckpt, learner, "classic_rob_v1", 101, 101, 1000, 100, 6,
                    collector=Collector(1, 2, False, "cpu"), league=league)
    before = sha256(ckpt.read_bytes()).hexdigest()
    args = ["--ckpt", str(ckpt), "--arch", "small_v1", "--out", str(out),
            "--slots", "2", "--threads", "1", "--batches", "2", "--episodes", "6", "--offset", "73"]
    main(args)
    data = json.loads(out.read_bytes())
    assert before == data["checkpoint_sha256"] == sha256(ckpt.read_bytes()).hexdigest()
    assert data["generation"] == 101 and data["episodes"] == 12
    assert data["first_seed"] == DEV_BASE + 73
    assert data["all"]["pre_update_kl"] < 1e-7 and data["all"]["forced"] > 0
    for key in ("by_stage", "by_public_multiplier"):
        assert sum(v["rows"] for v in data[key].values()) == data["all"]["rows"]
        assert sum(v["squared_error_share"] for v in data[key].values()) == pytest.approx(1.)
    with pytest.raises(ValueError, match="seed range"):
        main([*args, "--offset", str((1 << 62) - 10)])
