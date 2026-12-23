import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.combine_team import compose
from ddz.cli.cooperation_data import RULE, collect
from ddz.cli.fit_cooperation import replay_events
from ddz.nn.cooperation import PairNet
from ddz.nn.evidence import PAD, WINDOW, Responses, recent_plays, table_before
from ddz.nn.farmers import TeamPolicy
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import load_policy
from ddz.train.checkpoint import save_policy_only
from ddz.train.cooperation import examples, loss, predict


def test_history_excludes_bids_and_padding_and_reconstructs_two_passes():
    hist = torch.full((2, 12, 20), 255, dtype=torch.uint8)
    mask = torch.zeros((2, 12), dtype=torch.bool)
    # Double, single, pass, higher single, two passes, fresh lead, response.
    hist[0, :8, 15:19] = torch.tensor([[20, 15, 0, 0], [1, 4, 1, 1], [0, 15, 0, 0],
                                     [1, 8, 1, 1], [0, 15, 0, 0], [0, 15, 0, 0],
                                     [2, 3, 1, 2], [2, 6, 1, 2]])
    mask[0, :8] = True
    events = recent_plays(hist, mask)
    assert events.shape == (2, WINDOW+2, 3)
    assert events[0, 0].tolist() == [2, 6, 2]
    assert (events[0, 7:] == PAD).all() and (events[1] == PAD).all()
    assert (recent_plays(hist[:, :0], mask[:, :0]) == PAD).all()
    table, passed = table_before(events)
    assert table[0, :7].tolist() == [[2, 3], [15, 15], [1, 8], [1, 8], [1, 4], [1, 4], [15, 15]]
    assert passed[0, :7].tolist() == [False, False, True, False, True, False, False]
    summary, ranks = Responses()(events, torch.zeros((2, 109)))
    assert summary[1].count_nonzero() == ranks[1].count_nonzero() == 0
    assert summary[0].count_nonzero() and ranks[0].count_nonzero()


@pytest.mark.parametrize('landlord', [False, True])
def test_public_responses_match_prefix_and_roundtrip_without_hidden_cards(tmp_path, landlord):
    torch.manual_seed(887)
    torch.set_num_threads(1)
    pool = _ddz_cpp.EnvPool(2, 8, False)
    base = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    data = collect(pool, base, 'cpu', None, 'self', 'native', 333, 16, 5, landlord,
                   width=4, compact=True)
    # Future moves, rewards and private labels cannot change the encoder.
    traces = data['traces'].clone()
    traces.masked_fill_(torch.arange(traces.shape[-1]) >= data['pos'][:, None, None], -1)
    prefix = dict(data, traces=traces, rewards=None, down_target=None, landlord_target=None)
    events = replay_events(prefix, pool, landlord, 16)
    assert torch.equal(events, data['events'])
    before = data['public'].clone()
    prefix['public'] = 1-before
    with pytest.raises(ValueError, match='Wrong public state'):
        replay_events(prefix, pool, landlord, 16)
    b = dict(examples(data, landlord), events=events)
    with pytest.raises(ValueError, match='conditional'):
        PairNet(base.cfg.trunk_dim, evidence=True)
    net = PairNet(base.cfg.trunk_dim, landlord=landlord, conditional=True,
                  evidence=True, plans=True, width=4).eval()
    with pytest.raises(ValueError, match='Missing'):
        predict(net, examples(data, landlord))
    expected = predict(net, b)
    for x, y in zip(expected, predict(net, dict(b, hand=None, raw=None, unit=None))):
        assert torch.equal(x, y)
    value, _ = loss(net, b)
    value.backward()
    assert net.responses.local.weight.grad.norm() > 0
    assert net.responses.summary.weight.grad.norm() > 0
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    team = (compose(base, landlord_pair=net, landlord_margins=[0.]*3) if landlord else
            compose(base, pair=net, margins=[0.]*6))
    dest = tmp_path/'policy.pt'
    save_policy_only(dest, team, RULE, 139533, 33)
    reloaded, _ = load_policy(dest, torch.device('cpu'))
    head = reloaded.landlord_pair if landlord else reloaded.pair
    assert head.responses is not None and head.width == 4
    assert all(torch.equal(x, y) for x, y in zip(expected, predict(head, b)))
    collect(pool, base, 'cpu', None, 'self', 'native', 101, 6, 2, landlord,
            width=4, continuation=reloaded, compact=True)
