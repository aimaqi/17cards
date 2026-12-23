import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.auction_data import collect, outcomes, training_seed
from ddz.cli.audit_auction import verify
from ddz.cli.cooperation_data import training_seed as farmer_seed
from ddz.nn.auction import AuctionNet, groups, GROUPS
from ddz.nn.farmers import TeamPolicy
from ddz.nn.model import load_arch_config, Model
from ddz.train.auction import forecast, loss


def test_fresh_auction_domain_and_no_bootstrap_on_redeal():
    assert {training_seed(i) for i in range(40)}.isdisjoint(farmer_seed(i) for i in range(40))
    b = dict(seat=torch.tensor([0, 1]), root_redeal=torch.tensor([0, 1]),
             redeals=torch.tensor([[1, 0], [2, 1]]),
             rewards=torch.tensor([[[2, -1, -1], [-2, 1, 1]], [[-1, 2, -1], [-1, -1, 2]]]))
    assert outcomes(b).tolist() == [[0., -2.], [0., -1.]]


def test_replay_auction_and_private_input_exclusion():
    torch.set_num_threads(1)
    torch.manual_seed(52)
    cfg = load_arch_config('small_v1')
    team = TeamPolicy(Model(cfg).export_policy()).eval()
    pool = _ddz_cpp.EnvPool(2, 12, False)
    b = collect(pool, team, 'cpu', 'fixed', 0, 24)
    group = groups(b['public'])
    n = len(group)
    raw = outcomes(b)
    counts = dict(zip(GROUPS, torch.bincount(group, minlength=len(GROUPS)).tolist()))
    row = dict(auction='fixed', start=0, deals=24, decisions=counts, rows=n,
               changed=int((raw[:, 0] != raw[:, 1]).sum()))
    assert list(counts.values())[2:] == [24, 24, 24]
    assert verify(b, row, pool, batch=24) == n
    net = AuctionNet(cfg.trunk_dim).eval()
    batch = dict(b, raw=raw)
    altered = dict(batch, raw=-raw, seat=(b['seat']+1)%3, traces=None, rewards=None, deal=None)
    for old, new in zip(forecast(net, batch), forecast(net, altered)):
        assert torch.equal(old, new)
    cost, stats = loss(net, batch, .25)
    cost.backward()
    assert torch.isfinite(stats).all() and net.head.weight.grad.norm() > 0
    # An intervention must not also change another player's simultaneous choice.
    i = int(torch.where((group >= 2) & (b['seat'] == 0))[0][0])
    b['traces'][i, 1, b['pos'][i]+1] ^= 1
    with pytest.raises(ValueError, match='prefixes'):
        verify(b, row, pool, batch=24)


@pytest.mark.parametrize('plans', (False, True))
def test_auction_deployment_and_duplicated_tables(tmp_path, plans):
    import numpy as np
    from ddz.cli.bench_auction import matches, scores, variants
    from ddz.cli.combine_team import compose
    from ddz.nn.calibrated import CalibratedTeam
    from ddz.train.arena import DEV_BASE, load_policy, paired_score, play_batch
    from ddz.train.checkpoint import save_policy_only
    from ddz.cli.auction_data import RULE

    torch.set_num_threads(1)
    torch.manual_seed(123)
    device = torch.device('cpu')
    cfg = load_arch_config('small_v1')
    base = TeamPolicy(Model(cfg).export_policy()).eval()
    net = AuctionNet(cfg.trunk_dim, plans=plans).eval()
    # Deterministic auction, while leaving real PLAY decisions to both actors.
    with torch.no_grad():
        base.bid_head.fc2.weight.zero_()
        base.bid_head.fc2.bias.copy_(torch.tensor([0., 4., 0., -1., 0., -1.]))
        net.head.weight.zero_()
        net.head.bias.zero_()
        net.head.bias[5::5] = 1.
    candidate = compose(base, net, [1.]*5)
    path = tmp_path/'policy.pt'
    save_policy_only(path, candidate, RULE, 1, 10)
    deployed, _ = load_policy(path, device)
    assert isinstance(deployed, CalibratedTeam) and deployed.auction.plans == plans
    assert all(torch.equal(t, deployed.state_dict()[k]) for k, t in base.state_dict().items())
    with pytest.raises(ValueError, match='mixing'):
        compose(base, net, [1., 0., 0., 0., -1.])
    seeds = range(DEV_BASE, DEV_BASE+8)
    arms = variants()
    pool = _ddz_cpp.EnvPool(2, 24, False)
    compressed = list(matches(pool, seeds, base, net, device, arms, 'native', len(seeds)))
    direct = play_batch(pool, [deployed, base], seeds, 'free', device, False)
    assert len(compressed) == len(seeds)
    for i, cluster in enumerate(compressed):
        arm = scores(cluster, len(arms))
        rows = direct[6*i:6*i+6]
        assert arm[0] == 0 and np.isclose(arm[-1], paired_score(rows, 'free'))
        for t, j in zip(rows, cluster['indices'][-1]):
            assert t['picks'] == cluster['tables'][j]['picks']
            assert t['reward'] == cluster['tables'][j]['reward']
        assert max(row['robs'] for row in rows) > 0
