from itertools import combinations

import numpy as np
import pytest
import torch

from ddz.cli.combine_team import compose
from ddz.env.rules import parse_cards_text
from ddz.nn.auction import AuctionNet
from ddz.nn.bid_strength import BidStrength
from ddz.nn.farmers import TeamPolicy
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import load_policy
from ddz.train.checkpoint import save_policy_only


@pytest.mark.parametrize('text', ['33455668999JJKKAX', '33344445566789T22', '2244568TTQQQAAAXD'])
def test_every_run_probability_vs_all_physical_bottom_draws(text):
    torch.set_num_threads(1)
    net = BidStrength()
    own = parse_cards_text(text)
    assert own.sum() == 17
    hidden = np.repeat(np.arange(15), np.array([4]*13+[1, 1])-own)
    additions = np.array(list(combinations(hidden, 3)))
    assert len(additions) == 7770
    hands = own + (additions[:, :, None] == np.arange(15)).sum(1)
    draw, known = net.run_probabilities(torch.from_numpy(own).expand(2, -1), torch.tensor([True, False]))
    for i, (lo, hi, k) in enumerate(zip(net.starts, net.ends, net.layers)):
        assert hi <= 12
        assert draw[i].item() == pytest.approx((hands[:, lo:hi].min(1) > int(k)).mean(), abs=1e-7)
        assert known[i].item() == float(own[lo:hi].min() > int(k))
    local = net.rank_table[0, net.ranks, own.astype(np.int64), 0]
    for k in range(1, 5):
        np.testing.assert_allclose(local[:, 7+k], (hands >= k).mean(0), atol=1e-7)
    assert local[:, 12:16].sum().item() == pytest.approx(17.)
    assert local[:, 8:12].sum().item() == pytest.approx(20.)


def test_public_bottom_counts_only_once_and_never_used_before_call():
    net = BidStrength()
    # Two threes in hand and both remaining threes in the revealed bottom.
    farmer = net.rank_table[2, 0, 2, 2]
    assert farmer[8:].tolist() == [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
    landlord = net.rank_table[1, 0, 4, 2]
    assert landlord[8:].tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert torch.equal(net.rank_table[0, 0, 1, 2], net.rank_table[0, 0, 1, 0])
    # The two jokers are singletons. At a double the other joker is equally
    # likely to be in either hidden initial hand before conditioning on bids.
    assert net.rank_table[2, 14, 0, 0, 12:20].tolist() == [.5, 0, 0, 0, .5, 0, 0, 0]


def test_strength_gradients_and_export(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(113)
    base = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    bid = AuctionNet(base.cfg.trunk_dim, plans=True, strength=True).eval()
    cards = torch.zeros((5, 7, 15), dtype=torch.uint8)
    cards[:, 0] = torch.from_numpy(parse_cards_text('33455668999JJKKAX'))
    cards[2:, 4] = torch.from_numpy(parse_cards_text('7TD'))
    cards[2, 0] += cards[2, 4]
    pub = torch.zeros((5, 109), dtype=torch.uint8)
    pub[0, 0] = pub[1, 1] = 1
    pub[2:, 2] = 1
    pub[2:, 15:18] = torch.eye(3, dtype=torch.uint8)
    args = torch.randn(5, base.cfg.trunk_dim), cards, pub, torch.randn(5)
    before = bid(*args)
    sum(t.square().sum() for t in before).backward()
    assert all(torch.isfinite(p.grad).all() for p in bid.parameters())
    assert bid.strength.sequence[0].weight.grad.norm() > 0
    combined = compose(base, bid=bid, mix=[1.]*5)
    dest = tmp_path/'strength.pt'
    save_policy_only(dest, combined, 'classic_rob_v1', 139533, 100)
    restored, _ = load_policy(dest, torch.device('cpu'))
    assert restored.auction.strength is not None
    assert all(torch.equal(x, y) for x, y in zip(before, restored.auction(*args)))
