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


def test_gpu_csr_slice_and_league_active_anchor_sampling():
    from ddz.train.learner import _slice_csr_gpu

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lens = [1, 4, 2, 7, 3, 5]
    offsets = torch.tensor([0] + [sum(lens[: i + 1]) for i in range(len(lens))], dtype=torch.int64, device=device)
    total = int(offsets[-1].item())
    rec = torch.arange(total * 19, dtype=torch.uint8, device=device).reshape(total, 19)

    sub_idx = torch.tensor([3, 0, 5, 2], dtype=torch.int64, device=device)
    total_a = sum(lens[i] for i in [3, 0, 5, 2])
    rec_sl, off_sl, owner_sl = _slice_csr_gpu(rec, offsets, sub_idx, total_a)

    expected_off = [0, 7, 8, 13, 15]
    assert off_sl.cpu().tolist() == expected_off
    assert owner_sl.shape == (total_a,)
    for row_i, orig_i in enumerate([3, 0, 5, 2]):
        s0, e0 = int(offsets[orig_i]), int(offsets[orig_i + 1])
        s1, e1 = expected_off[row_i], expected_off[row_i + 1]
        assert torch.equal(rec_sl[s1:e1], rec[s0:e0])
        assert (owner_sl[s1:e1] == row_i).all()

    # League active_anchors_per_gen=2 must limit each generation to <=2 frozen anchors
    # while visiting all stored anchors across generations
    cfg = load_arch_config("small_v1")
    pol = Model(cfg).export_policy().to(device)
    league = LeaguePool(device=device, max_recent_anchors=8, active_anchors_per_gen=2, seed=123)
    for g in range(8):
        league.add_anchor(pol, generation=g)
    seen_all: set[int] = set()
    ep = 1
    for _ in range(30):
        plan, ep = league.build_generation_plan(64, "classic_rob_v1", ep)
        gen_anchors = {p for spec in plan for p in spec.seat_policy if p != 0}
        assert 1 <= len(gen_anchors) <= 2
        seen_all.update(gen_anchors)
    assert len(seen_all) == 8


def test_gru_dense_causal_matches_packed_forward_and_backward():
    import copy
    import torch.nn.functional as F
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    from ddz.nn.history import GruFullHistory

    torch.manual_seed(42)
    g_dense = GruFullHistory(128)
    g_pack = copy.deepcopy(g_dense)
    x = torch.randn(8, 25, 57)
    lens = torch.tensor([0, 1, 3, 7, 12, 25, 0, 9])
    mask = torch.arange(25)[None, :] < lens[:, None]

    y_dense = g_dense(x, mask)

    mask_f = mask.float()
    y_pack = torch.zeros_like(y_dense)
    vr = lens > 0
    sx = F.silu(g_pack.event_proj(x[vr])) * mask_f[vr].unsqueeze(-1)
    pk = pack_padded_sequence(sx, lens[vr], batch_first=True, enforce_sorted=False)
    po, hn = g_pack.gru(pk)
    so, _ = pad_packed_sequence(po, batch_first=True, total_length=25)
    mh = (so * mask_f[vr].unsqueeze(-1)).sum(1) / lens[vr].float().unsqueeze(-1)
    y_pack[vr] = torch.cat([hn.squeeze(0), mh], dim=-1)

    assert torch.allclose(y_dense, y_pack, atol=1e-5)
    w = torch.randn_like(y_dense)
    (y_dense * w).sum().backward()
    (y_pack * w).sum().backward()
    for p1, p2 in zip(g_dense.parameters(), g_pack.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4)
