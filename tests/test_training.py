from __future__ import annotations

from pathlib import Path
import torch

from ddz import _ddz_cpp
from ddz.nn.model import Model, load_arch_config
from ddz.train.checkpoint import load_checkpoint, save_checkpoint, save_policy_only
from ddz.train.collector import Collector
from ddz.train.league import LeaguePool
from ddz.train.learner import Learner, LearnerConfig, _compute_belief_loss


def test_belief_loss_handles_zero_unknown_and_capacity_masks():
    beta = torch.randn(3, 15, 3, requires_grad=True)
    bt = torch.zeros(3, 15, 3, dtype=torch.uint8)
    # Row 0: completely known (N=0) -> contributes 0, no NaN
    # Row 1: bottom revealed (container 2 cap == 0), unknown cards split between rel1 & rel2
    bt[1, 0, 0] = 2
    bt[1, 5, 1] = 1
    # Row 2: pre-reveal (all 3 containers active)
    bt[2, 12, 2] = 1
    bt[2, 3, 0] = 2
    bt[2, 7, 1] = 3

    loss = _compute_belief_loss(beta, bt)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
    assert torch.isfinite(beta.grad).all()
    # Row 0 has N=0 -> strictly zero gradient!
    assert torch.equal(beta.grad[0], torch.zeros(15, 3))
    # Row 1 container 2 has capacity 0 -> strictly zero gradient!
    assert torch.equal(beta.grad[1, :, 2], torch.zeros(15))


def test_env_pool_heterogeneous_league_and_ppo_closed_loop(tmp_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_arch_config("small_v1")
    model = Model(cfg)
    learner = Learner(
        model=model,
        cfg=LearnerConfig(
            score_scale=16.0,
            ppo_epochs=2,
            minibatch_states=128,
            microbatch_max_states=128,
            microbatch_max_actions=8192,
        ),
        device=device,
        seed=7,
    )
    collector = Collector(
        num_threads=4,
        envs_per_thread=8,
        pin_cores=False,
        device=device,
        seed=9,
    )
    league = LeaguePool(device=device, snapshot_interval=1, seed=11)
    # Add two frozen anchors so 70/20/10 heterogeneous seating is exercised immediately
    league.add_anchor(learner.publish(), generation=0)
    league.add_anchor(learner.publish(), generation=0)

    next_ep = 1
    for gen in range(1, 3):
        pol = learner.publish()
        pmap = league.build_policy_map(pol)
        plan, next_ep = league.build_generation_plan(32, "classic_rob_v1", next_ep)
        batch, cstats = collector.collect(
            plan=plan,
            policies=pmap,
            full_history=cfg.uses_gru,
            redeal_zero_bootstrap=True,
        )
        assert cstats.num_episodes == 32
        assert batch.num_rows > 0
        # Because some seats are frozen anchors, valid train rows < total decisions across all seats
        assert batch.num_rows < cstats.total_decisions_all_seats

        tstats = learner.update(batch)
        assert tstats.opt_steps > 0
        for val in (tstats.loss_total, tstats.loss_pi, tstats.loss_v, tstats.loss_b, tstats.entropy):
            assert torch.isfinite(torch.tensor(val))

    # Verify atomic checkpoint save/load + PolicyOnly export
    ckpt_path = tmp_path / "ckpt_latest.pt"
    pol_path = tmp_path / "policy_latest.pt"
    save_checkpoint(ckpt_path, learner, "classic_rob_v1", 2, next_ep, 1000, 64, 32)
    save_policy_only(pol_path, learner.publish(), "classic_rob_v1", 2, 1000)
    assert ckpt_path.exists() and pol_path.exists()

    model2 = Model(cfg)
    learner2 = Learner(model2, learner.cfg, device=device)
    loaded = load_checkpoint(ckpt_path, learner2)
    assert loaded["generation"] == 2
    assert abs(learner2.adv_rms - learner.adv_rms) < 1e-6
    for (k1, v1), (k2, v2) in zip(model.state_dict().items(), model2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
