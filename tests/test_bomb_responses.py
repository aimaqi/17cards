import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.advisor import load_policy_from_path
from ddz.cli.audit_chain import bomb_tags, check_planner
from ddz.cli.audit_cooperation import verify_pairs, verify_paths
from ddz.cli.audit_rocket import compare, positions, possible_counters, summarize
from ddz.cli.bomb_policy import attach
from ddz.cli.combine_team import compose, verify_unchanged
from ddz.cli.cooperation_data import RULE, collect, training_seed
from ddz.cli.screen_rocket import verify_team
from ddz.nn.closing import implementation_digest
from ddz.nn.bombs import adjust_bombs, alternatives, confirm_bombs, specialist
from ddz.nn.cooperation import PairNet
from ddz.nn.farmers import TeamPolicy
from ddz.nn.model import Model, load_arch_config
from ddz.obs.csr import segment_owner
from ddz.train.arena import actor_inputs, greedy
from ddz.train.checkpoint import save_policy_only
from ddz.train.cooperation import examples, predict


def team():
    torch.manual_seed(5231)
    torch.set_num_threads(1)
    base = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    return base, compose(base, landlord_pair=PairNet(base.cfg.trunk_dim, landlord=True),
                         landlord_margins=[.5]*3, certified_close=True, recapture=True, landlord_chain=2)


def previous_deal(size=1):
    # A landlord with 19 cards faces 667788. All three choices are legal.
    pool = _ddz_cpp.EnvPool(1, size, False)
    specs = [_ddz_cpp.EpisodeSpec(i, 9223372037614577801, RULE, [0]*3) for i in range(size)]
    pool.reset_prefixes(specs, [[1, 1, 0, 1, 1, 0, 1, 3, 2, 2, 0, 0, 43]]*size)
    b, = pool.gather_batches(True, 16)
    return pool, b


def test_bomb_audit_distinguishes_rocket_order_from_rank_and_passing():
    skip, single, low, high, rocket = np.zeros((5, 19), dtype=np.int32)
    single[15], rocket[15] = 1, 14
    low[15:17], high[15:17] = [13, 2], [13, 12]
    assert bomb_tags(low, rocket) == ('change_bomb', 'use_rocket_first')
    assert bomb_tags(rocket, low) == ('change_bomb', 'save_rocket')
    assert bomb_tags(low, high) == ('change_bomb', 'higher_quad')
    assert bomb_tags(high, low) == ('change_bomb', 'lower_quad')
    assert bomb_tags(rocket, skip) == ('hold',)
    assert bomb_tags(skip, rocket) == ('take',)
    assert bomb_tags(single, low) == ('ordinary_cover_to_bomb',)
    assert bomb_tags(low, single) == ('bomb_to_ordinary_cover',)
    assert bomb_tags(single, skip) == ()


def test_rocket_diagnostic_requires_identical_weights_and_current_planner():
    import copy
    _, base = team()
    candidate = copy.deepcopy(base)
    candidate.landlord_chain = 6
    verify_team(base, candidate)
    candidate.landlord_margin[0] += .1
    with pytest.raises(ValueError, match='protected parameter'):
        verify_team(base, candidate)
    check_planner({'rocket_sha256': implementation_digest(6)}, 6, [])
    with pytest.raises(ValueError, match='rocket planner'):
        check_planner({'rocket_sha256': implementation_digest(4)}, 6, [])


def test_rocket_audit_one_position_per_deal_and_public_counter_bound():
    pair = np.zeros((5, 2, 19), dtype=np.int32)
    pair[:, :, 15] = [[13, 14], [14, 13], [14, 13], [0, 14], [13, 14]]
    pair[:, 1, 16] = [15, 10, 12, 15, 15]
    deals = np.array([1, 1, 1, 2, 3])
    pos = np.array([23, 16, 16, 5, 19])
    assert positions(deals, pos, pair).tolist() == [2, 4]
    unseen = np.zeros((3, 15), dtype=np.int32)
    unseen[0, [1, 12]] = 4
    unseen[1:, 12] = 4
    sizes = np.array([[4, 4], [3, 1], [4, 0]])
    ranks = np.array([1, 1, 12])
    assert possible_counters(unseen, sizes, ranks).tolist() == [1, 0, 0]


def test_multiple_bombs_include_pass_and_apply_only_best_approved_change():
    _, actor = team()
    pool, b = previous_deal(7)
    obs, legal = actor_inputs(actor, b, 'cpu')
    owner = segment_owner(legal.offsets, total_actions=len(legal.rec))
    assert obs.public[:, 23].tolist() == [19]*7
    assert legal.rec[:3, 15:17].tolist() == [[0, 15], [13, 2], [13, 12]]
    solved = torch.zeros(7, dtype=torch.bool)
    solved[1] = True
    obs.public[2, 22] = 1
    obs.public[3, 15:17] = torch.tensor([0, 1])
    obs.public[4, 23:26] = torch.tensor([8, 8, 8])
    obs.public[5, 23] = 4
    scores = torch.tensor([.3, .5, .1]*7)
    scores[-3] = 1.
    _, rows, others = alternatives(obs.public, legal.rec, owner, scores, solved)
    assert rows.tolist() == [0, 0, 6, 6]
    assert others.tolist() == [0, 2, 19, 20]

    def rank(h, cards, public, recent, pair, gap, **kwargs):
        assert len(h) == 2 and kwargs['pair_to_state'].tolist() == [0, 0, 1, 1]
        return torch.tensor([.45, .7, .8, .2]), None, None, None

    def choose(limits):
        result = adjust_bombs(rank, torch.tensor(limits), actor.encode(obs), obs, legal,
                              owner, scores, solved)
        return result.reshape(-1, 3).argmax(1).tolist()

    assert choose([0., 0., 0.]) == [2, 1, 1, 1, 1, 1, 1]
    assert choose([0., .9, .8]) == [1, 1, 1, 1, 1, 1, 0]
    scores[0] = 1.
    legal.rec[0, 15] = 1  # Ordinary response stays with incumbent.
    assert alternatives(obs.public, legal.rec, owner, scores, solved)[1].tolist() == [6, 6]


def test_review_needs_both_lower_value_and_insufficient_preference():
    _, actor = team()
    pool, b = previous_deal(7)
    obs, legal = actor_inputs(actor, b, 'cpu')
    obs.public[3, 15:17] = torch.tensor([0, 1])
    obs.public[4, 23] = 10
    idx = torch.arange(21).reshape(7, 3)[:, :2].clone()
    idx[5] = idx[5].flip(0)
    use = torch.tensor([True]*6 + [False])

    def review(h, cards, pub, recent, pair, gap, **kwargs):
        assert len(h) == 3 and (pair[:, :, 15] == torch.tensor([0, 13])).all()
        return torch.tensor([.1, .25, .1]), None, torch.tensor([[2., 1.], [2., 1.], [1., 2.]]), None

    veto = confirm_bombs(review, actor.encode(obs), obs, legal, torch.zeros(21), idx, use)
    assert veto.tolist() == [True] + [False]*6


def test_order_only_does_not_initiate_or_cancel_bombs(tmp_path):
    _, actor = team()
    pool, b = previous_deal(3)
    obs, legal = actor_inputs(actor, b, 'cpu')
    owner = segment_owner(legal.offsets, total_actions=len(legal.rec))
    scores = torch.tensor([.3, .5, .1]*2 + [1., .3, .2])

    def rank(h, cards, pub, recent, pair, gap, **kwargs):
        assert len(h) == 2
        return torch.tensor([.8, .7, .5, .7]), None, None, None

    z = adjust_bombs(rank, torch.zeros(3), actor.encode(obs), obs, legal, owner,
                     scores, torch.zeros(3, dtype=torch.bool), multiple=True, order_only=True)
    assert z.reshape(-1, 3).argmax(1).tolist() == [1, 2, 0]
    guard = PairNet(actor.cfg.trunk_dim, landlord=True, plans=True, conditional=True,
                    evidence=True, control=True, pressure=True)
    candidate = attach(actor, specialist(actor.cfg.trunk_dim), [0]*3, guard=guard, order_only=True)
    save_policy_only(tmp_path/'review.pt', candidate, RULE, 139533, 0)
    loaded, _ = load_policy_from_path(tmp_path/'review.pt', 'small_v1', torch.device('cpu'))
    assert loaded.bomb_order_only and loaded.multiple_bombs and loaded.bomb_guard is not None
    verify_unchanged(candidate, loaded, ())
    np.testing.assert_array_equal(greedy(candidate, b, 'cpu', False, False),
                                  greedy(loaded, b, 'cpu', False, False))
    guard_only = attach(actor, None, None, guard=guard)
    save_policy_only(tmp_path/'guard.pt', guard_only, RULE, 139533, 0)
    restored, label = load_policy_from_path(tmp_path/'guard.pt', 'small_v1', torch.device('cpu'))
    assert restored.bomb_pair is None and restored.bomb_guard is not None
    assert '中盘出炸复核' in label and '中盘炸弹顺序' not in label
    verify_unchanged(actor, restored, ())
    np.testing.assert_array_equal(greedy(guard_only, b, 'cpu', False, False),
                                  greedy(restored, b, 'cpu', False, False))


def test_group_replay_training_and_export(tmp_path):
    base, actor = team()
    net = specialist(base.cfg.trunk_dim)
    pool = _ddz_cpp.EnvPool(4, 64, False)
    shard = collect(pool, base, 'cpu', None, 'self', 'fixed', 58000000, 128, 5, True,
                    width=6, compact=True, continuation=actor, bomb_paths=True)
    n = len(shard['deal'])
    ranks = torch.bincount(shard['choice_rank'].long(), minlength=7)[2:].tolist()
    assert ranks[0] > ranks[1] > 0
    meta = dict(rows=n, ranks=ranks, roots=ranks[0], start=58000000, deals=128, lineup='self',
                changed=int((shard['rewards'][:, 0] != shard['rewards'][:, 1]).any(1).sum()),
                decisions={'opening': 0, 'regain': 0, 'response': n})
    assert verify_pairs(shard, meta, pool, 128, True, 6, bomb_paths=True) == n
    rocket = compare(shard, pool)
    groups = summarize(rocket)
    assert groups['all']['deals'] == len(set(rocket['deal'])) > 0
    assert groups['no_counter_possible']['countered'] == 0
    assert groups['all']['landlord_delta'] == int(rocket['rocket'].sum()-rocket['quad'].sum())
    with pytest.raises(ValueError, match='Repeated'):
        summarize({k: np.repeat(v, 2) for k, v in rocket.items()})
    fields = examples(shard, True)
    fields['events'] = shard['events']
    assert torch.isin(fields['pair'][:, :, 15], torch.tensor([0, 13, 14])).all()
    diff = predict(net.eval(), fields)[0]
    assert torch.equal(diff, predict(net, dict(fields, hand=None, raw=None, unit=None))[0])
    data = {k: v.numpy() for k, v in shard.items()}
    wrong = data['public'].copy()
    wrong[0, 22] = 1
    with pytest.raises(ValueError, match='bomb'):
        verify_paths(dict(data, public=wrong), 6, bomb_paths=True)
    with pytest.raises(ValueError, match='margin'):
        attach(actor, net, [0, -1, 0])
    candidate = attach(actor, net, [0, 0, 0])
    save_policy_only(tmp_path/'bomb.pt', candidate, RULE, 139533, 0)
    deployed, label = load_policy_from_path(tmp_path/'bomb.pt', 'small_v1', torch.device('cpu'))
    assert '中盘让牌' in label
    verify_unchanged(actor, deployed, ())
    verify_unchanged(candidate, deployed, ())
    roots = torch.where(shard['choice_rank'] == 2)[0]
    pool = _ddz_cpp.EnvPool(1, len(roots), False)
    specs = [_ddz_cpp.EpisodeSpec(i, training_seed(int(shard['deal'][j]), True), RULE, [0]*3)
             for i, j in enumerate(roots)]
    pool.reset_prefixes(specs, [shard['traces'][j, 0, :shard['pos'][j]].tolist() for j in roots])
    batch, = pool.gather_batches(True, 16)
    np.testing.assert_array_equal(greedy(actor, batch, 'cpu', False, False), shard['moves'][roots, 0])
    np.testing.assert_array_equal(greedy(deployed, batch, 'cpu', False, False),
                                  greedy(candidate, batch, 'cpu', False, False))
