from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli import bench_pressure
from ddz.cli.advisor import load_policy_from_path
from ddz.cli.audit_cooperation import verify_pairs, verify_paths
from ddz.cli.bench_search import replay
from ddz.cli.bench_cooperation import propose
from ddz.cli.combine_team import compose
from ddz.cli.cooperation_data import RULE, collect, training_seed
from ddz.cli.fit_cooperation import counter_bombs
from ddz.cli.inspect_pairs import control_stats, first_swaps
from ddz.cli.review_cooperation import compare
from ddz.eval.assets import digest
from ddz.nn.auction import AuctionNet
from ddz.nn.cooperation import PairNet
from ddz.nn.farmers import TeamPolicy
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import DEV_BASE, greedy
from ddz.train.checkpoint import save_policy_only
from ddz.train.cooperation import (examples, loss, path_batches, path_groups, predict,
                                   preference, trick_outcomes)


def test_rocket_sampling_uses_only_public_possibility_of_a_higher_bomb():
    cards = np.zeros((5, 7, 15), np.uint8)
    cards[:, 0, 13:] = 1
    cards[:, 0, 5] = cards[:, 6, 10] = 4
    cards[1, 0, 13] = 0
    cards[2, 0, 5] = 3
    cards[3, 6, 10], cards[3, 6, 2] = 3, 4
    cards[4, 0, 12] = 4
    assert bench_pressure.rocket_opportunities(cards).tolist() == [True, False, False, False, True]


def test_pressure_deals_selected_before_play_and_checked_at_settlement(monkeypatch):
    pool = _ddz_cpp.EnvPool(2, 8, False)
    started = False

    def choose(actor, b, *args):
        pub = b['public']
        assert 'slot_ids' not in b
        if not started:
            assert not pub[:, 3].any()
        if actor == 'candidate':
            assert (pub[:, 3] & pub[:, 15]).all()
        # All three rob. Only the landlord and one farmer double.
        bid = np.where(pub[:, 2], pub[:, 15] | pub[:, 16], 1)
        return np.where(pub[:, 3], np.diff(b['offsets'])-1, bid).astype(np.int32)

    monkeypatch.setattr(bench_pressure, 'greedy', choose)
    deals = bench_pressure.select(pool, DEV_BASE, 7, 4, 'base', 'cpu', 24, 8)
    assert deals == [(DEV_BASE+i, 24.) for i in range(7)]
    with pytest.raises(ValueError, match='Not enough'):
        bench_pressure.select(pool, DEV_BASE, 7, 4, 'base', 'cpu', 25, 8)
    started = True
    actors = {'A': 'base', 'B': 'candidate'}
    rows = list(bench_pressure.compare(pool, deals, actors, 4, 'cpu'))
    assert all(r['A']['picks'] == r['B']['picks'] for r in rows)
    result = bench_pressure.report(rows, list(actors), 20)
    assert result['B']['score_change']['mean_diff'] == result['B']['loss_change']['mean_diff'] == 0
    with pytest.raises(ValueError, match='differs'):
        list(bench_pressure.compare(pool, [(DEV_BASE, 16.)], actors, 1, 'cpu'))


def test_rank_only_siblings_and_compare_against_their_common_anchor():
    ranks = torch.tensor([2, 3, 4, 2, 2, 3, 2, 3, 4])
    groups = path_groups(ranks, 4)
    assert groups.tolist() == [[0, 1, 2], [3, -1, -1], [4, 5, -1], [6, 7, 8]]
    seen, pairs = [], set()
    for ix, (i, j) in path_batches(groups, 6):
        seen.extend(ix.tolist())
        pairs.update(zip(ix[i].tolist(), ix[j].tolist(), strict=True))
    assert sorted(seen) == list(range(9))
    assert pairs == {(0, 1), (0, 2), (1, 2), (4, 5), (6, 7), (6, 8), (7, 8)}
    with pytest.raises(ValueError, match='Noncontiguous'):
        path_groups(torch.tensor([2, 4, 2]), 4)
    # Both challengers beat the original, but the second is worth twice
    # as much. Only that extra comparison breaks symmetry at high logits.
    z = torch.tensor([5., 5.], requires_grad=True)
    rivals = torch.tensor([0]), torch.tensor([1])
    pref = preference(z, torch.tensor([2., 4.]), torch.ones(2), rivals)
    pref.backward()
    assert z.grad[0] > 0 > z.grad[1]
    assert preference(z, torch.zeros(2), torch.ones(2), rivals) == 0


def test_compare_relead_trials_requires_matched_baseline_and_replay(tmp_path):
    def trial(name, scores, base=-2):
        folder = tmp_path/name
        folder.mkdir()
        path = folder/'tables.jsonl'
        with path.open('w') as f:
            for i, score in enumerate(scores):
                common = dict(seed=DEV_BASE+i, landlord=0)
                print(json.dumps(dict(base=dict(common, reward=[base]),
                                      regain=dict(common, reward=[score]))), file=f)
        key = digest(path)
        meta = dict(pair=name, arms=dict(base=[0, .5], regain=[2, .5]), score='landlord_half',
                    count=len(scores), offset=0, tables_sha256=key)
        (folder/'summary.json').write_text(json.dumps(meta))
        (folder/'audit.json').write_text(json.dumps(dict(source=key, deals=len(scores))))
        return folder

    a = trial('a', [4, -2, 4, 4])
    b = trial('b', [-2, -2, 2, 4])
    result = compare(a, b, 50)['results']['regain']
    assert result['score_change']['mean_diff'] == 1
    assert result['win_pp_change']['mean_diff'] == 25
    assert (result['better'], result['worse']) == (2, 0)
    with pytest.raises(ValueError, match='baseline'):
        compare(a, trial('c', [-2]*4, base=4), 50)
    (b/'tables.jsonl').write_text('')
    with pytest.raises(ValueError, match='stale replay'):
        compare(a, b, 50)


def actual_trick(seed, prefix, continuation):
    env = replay(seed, prefix)
    root, = env.pending()
    for i, pick in enumerate(continuation):
        seat, = env.pending()
        step = env.step({seat: env.legal(seat)[pick]})
        if step.done:
            return [(seat-root) % 3 + 3, 0, int(0 < i <= 2)]
        if env.table_owner < 0:
            leader, = env.pending()
            return [(leader-root) % 3, int(i == 2), 0]
    raise AssertionError('Unexpected end of trace')


def test_pressure_labels_replay_and_deployed_replacement(tmp_path):
    torch.manual_seed(1203)
    torch.set_num_threads(1)
    actor = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    previous = PairNet(actor.cfg.trunk_dim, landlord=True, control=True)
    team = compose(actor, landlord_pair=previous, landlord_margins=[0.]*3,
                   certified_close=True, recapture=True)
    pool = _ddz_cpp.EnvPool(4, 32, False)
    shard = collect(pool, actor, 'cpu', None, 'self', 'fixed', 450, 96, 4, True,
                    compact=True, continuation=team, pressure=True)
    b = examples(shard, True)
    assert not (b['group'] == 0).any()
    y = trick_outcomes(shard, b['pair'], consecutive=True)
    counter = counter_bombs(shard, b['pair'], pool, batch=128)
    for i, pos in enumerate(shard['pos'].tolist()):
        seed = training_seed(int(shard['deal'][i]), True)
        for arm in (0, 1):
            picks = shard['traces'][i, arm].tolist()
            env = replay(seed, picks[:pos])
            leads, bomb, retained = 0, False, False
            for t, pick in enumerate(picks[pos:]):
                seat, = env.pending()
                move = env.legal(seat)[pick]
                if 0 < t <= 2 and move.kind >= 13 and b['pair'][i, arm, 15]:
                    bomb = True
                step = env.step({seat: move})
                if step.done:
                    retained = seat == env.landlord
                    break
                if env.table_owner < 0:
                    leader, = env.pending()
                    leads += 1
                    retained = leader == env.landlord
                    if not retained or leads == 2:
                        break
            assert bool(y[i, arm, 3]) == retained
            assert bool(counter[i, arm]) == bomb
    # The untrained test policy may never bomb. On deal 11 the next farmer
    # has a bomb over the landlord's first single. Compare it to two passes.
    prefix = [1, 0, 0, 0, 0, 0, 0]
    game = replay(training_seed(11, True), prefix)
    seat, = game.pending()
    reply = next(i for i, action in enumerate(game.legal(seat)) if action.kind >= 13)
    sample = dict(deal=torch.tensor([11]), pos=torch.tensor([6]),
                  traces=torch.tensor([[prefix+[reply, 0], prefix+[0, 0]]]))
    assert counter_bombs(sample, torch.ones(1, 2, 19), pool).tolist() == [[1, 0]]
    b['trick'] = torch.cat((y, counter.unsqueeze(-1)), 2)
    net = PairNet(actor.cfg.trunk_dim, landlord=True, control=True, pressure=True).eval()
    loss(net, b)[0].backward()
    assert net.pressure.weight.grad.norm() > 0
    expected = predict(net, b, report=True)
    blind = dict(b, trick=None, hand=None, raw=None, unit=None)
    for x, z in zip(expected, predict(net, blind, report=True), strict=True):
        torch.testing.assert_close(x, z)
    candidate = compose(actor, landlord_pair=net, landlord_margins=[.5]*3,
                        certified_close=True, recapture=True)
    save_policy_only(tmp_path/'pressure.pt', candidate, RULE, 139533, 0)
    candidate, _ = load_policy_from_path(tmp_path/'pressure.pt', 'small_v1', torch.device('cpu'))
    assert candidate.landlord_pair.pressure is not None
    pool.reset_generation([_ddz_cpp.EpisodeSpec(i, 100+i, RULE, [0]*3) for i in range(24)])
    changed = 0
    while not pool.is_done():
        x, = pool.gather_batches(True, 16)
        prior = greedy(team, x, 'cpu', False, False)
        result = greedy(candidate, x, 'cpu', False, False)
        idx, _, use = propose(actor, net, x, 'cpu', team, thresholds=.5)
        np.testing.assert_array_equal(prior, idx[:, 0])
        np.testing.assert_array_equal(result, np.where(use, idx[:, 1], idx[:, 0]))
        changed += use.sum()
        assert x['public'][use, 15].all()
        result[x['public'][:, 0].astype(bool)] = 1
        pool.step_batches(x['slot_ids'], x['seats'], result, np.zeros(len(result), np.float32))
    assert changed


def test_terminal_labels_and_pass_as_second_pass():
    public = torch.zeros(2, 109, dtype=torch.uint8)
    public[0, 22] = 1
    public[1, 30] = 1
    # Lead at index zero, then the next or the last player goes out.
    # On the second row, passing hands the lead to seat 1, while
    # overtaking with two following passes returns the lead to seat 0.
    traces = torch.tensor([[[0, 3, -1, -1], [2, 0, 1, -1]],
                           [[0, 0, -1, -1], [1, 0, 0, 0]]])
    shard = dict(pos=torch.zeros(2, dtype=torch.long), public=public,
                 traces=traces, moves=traces[:, :, 0])
    pair = torch.zeros(2, 2, 19, dtype=torch.uint8)
    pair[:, :, 15] = torch.tensor([[1, 2], [0, 1]])
    assert trick_outcomes(shard, pair).tolist() == [[[4, 0, 1], [5, 0, 1]],
                                                   [[1, 0, 0], [0, 1, 0]]]


@pytest.mark.parametrize('regain_only', [False, True])
def test_team_intervention_matches_both_real_checkpoints(regain_only):
    torch.manual_seed(545)
    torch.set_num_threads(1)
    actor = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    dim = actor.cfg.trunk_dim
    settings = dict(bid=AuctionNet(dim, plans=True), mix=[1.]*5, pair=PairNet(dim, plans=True),
                    margins=[0.]*6, certified_close=True, recapture=True)
    team = compose(actor, **settings)
    net = PairNet(dim, landlord=True, plans=True, conditional=True, evidence=True,
                  width=4, control=True, regain_only=regain_only).eval()
    combined = compose(actor, **settings, landlord_pair=net, landlord_margins=[0.]*3)
    pool = _ddz_cpp.EnvPool(4, 4, False)
    pool.reset_generation([_ddz_cpp.EpisodeSpec(i, i+1000, RULE, [0]*3) for i in range(16)])
    changes = 0
    while not pool.is_done():
        b, = pool.gather_batches(True, 16)
        base = greedy(team, b, 'cpu', False, False)
        deployed = greedy(combined, b, 'cpu', False, False)
        idx, value, eligible = propose(actor, net, b, 'cpu', team)
        assert np.array_equal(base, idx[:, 0])
        assert np.array_equal(deployed, np.where(eligible & (value > 0), idx[:, 1], idx[:, 0]))
        assert b['public'][base != deployed, 15].all()
        if regain_only:
            assert b['public'][base != deployed, 22].all()
            assert (b['public'][base != deployed, 26] > 0).all()
        changes += int((base != deployed).sum())
        # An untrained bidder may decline on every deal. After checking
        # the bid choices, force CALL to exercise all three PLAY seats.
        deployed[b['public'][:, 0].astype(bool)] = 1
        pool.step_batches(b['slot_ids'], b['seats'], deployed, np.zeros(len(base), np.float32))
    assert changes


def test_all_relead_paths_share_the_anchor_and_use_the_best_score():
    torch.manual_seed(876)
    torch.set_num_threads(1)
    actor = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    team = compose(actor, certified_close=True, recapture=True)
    pool = _ddz_cpp.EnvPool(4, 16, False)
    data = collect(pool, actor, 'cpu', None, 'self', 'fixed', 100, 48, 2, True, width=4,
                   compact=True, fork_batch=64, continuation=team, regain_paths=True)
    ranks = torch.bincount(data['choice_rank'].long(), minlength=5)[2:].tolist()
    size = len(data['deal'])
    row = dict(rows=size, roots=ranks[0], start=100, deals=48, lineup='self', ranks=ranks,
               changed=int((data['rewards'][:, 0]!=data['rewards'][:, 1]).any(1).sum()),
               decisions={'opening': 0, 'regain': size, 'response': 0})
    assert 0 < ranks[2] <= ranks[1] <= ranks[0]
    assert verify_pairs(data, row, pool, 64, True, 4, True) == size
    # One state per root must give the same preferences, hidden counts and
    # trick predictions as evaluating each of its up to three paths separately.
    net = PairNet(actor.cfg.trunk_dim, landlord=True, plans=True, conditional=True,
                  evidence=True, width=4, control=True, regain_only=True).eval()
    b = examples(data, landlord=True)
    b.update(trick=trick_outcomes(data, b['pair']), events=data['events'])
    roots = data['choice_rank'] == 2
    with torch.inference_mode():
        separate = predict(net, b, report=True)
        grouped = net(*(b[k][roots] for k in ('h', 'cards', 'public', 'recent')),
                      b['pair'], b['gap'], events=b['events'][roots],
                      report=True, pair_to_state=roots.long().cumsum(0) - 1)
        for x, y in zip(separate, grouped, strict=True):
            torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)
        stats = control_stats(grouped[-1], b)
        assert stats['control_or_win']['observed'] == pytest.approx(
            (b['trick'][:, :, 0] % 3 == 0).float().mean().item())
        assert 0 <= stats['further_multiplier']['brier'] <= 1
    arrays = {k: v.numpy() for k, v in data.items()}
    ix = first_swaps(arrays['deal'], arrays['pos'], np.ones(size, bool), arrays['choice_rank'].astype(float))
    for j in ix:
        same = arrays['deal'] == arrays['deal'][j]
        assert arrays['pos'][j] == arrays['pos'][same].min()
        actual = same & (arrays['pos'] == arrays['pos'][j])
        assert arrays['choice_rank'][j] == arrays['choice_rank'][actual].max()
    index = np.flatnonzero(arrays['choice_rank'] == 3)[0]
    arrays['traces'][index, 0, 0] ^= 1
    with pytest.raises(ValueError, match='Inconsistent paths'):
        verify_paths(arrays, 4)


@pytest.mark.parametrize('landlord', [False, True])
def test_next_lead_labels_match_real_engine_and_never_enter_actor(tmp_path, landlord):
    torch.manual_seed(5053)
    torch.set_num_threads(1)
    actor = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    shard = collect(_ddz_cpp.EnvPool(4, 12, False), actor, 'cpu', None, 'self', 'native',
                    407, 48, 5, landlord, width=4, compact=True)
    data = examples(shard, landlord)
    y = trick_outcomes(shard, data['pair'])
    for i, (deal, pos) in enumerate(zip(shard['deal'].tolist(), shard['pos'].tolist())):
        for arm in (0, 1):
            moves = shard['traces'][i, arm].tolist()
            expected = actual_trick(training_seed(deal, landlord), moves[:pos], moves[pos:])
            assert y[i, arm].tolist() == expected
    assert y[:, :, 1].any()
    broken = dict(shard, moves=shard['moves'].flip(1))
    with pytest.raises(ValueError, match='root'):
        trick_outcomes(broken, data['pair'])
    data.update(trick=y, events=shard['events'])
    head = PairNet(actor.cfg.trunk_dim, landlord=landlord, plans=True, conditional=True,
                   evidence=True, width=4, control=True).eval()
    expected = predict(head, data, report=True)
    changed = dict(data, trick=None, hand=None, raw=None, unit=None)
    for a, b in zip(expected, predict(head, changed, report=True), strict=True):
        assert torch.equal(a, b)
    value, parts = loss(head, data, .25, 1.5 if landlord else 1.)
    value.backward()
    assert parts.shape == (6,) and head.control.weight.grad.norm() > 0
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())
    mix = (compose(actor, landlord_pair=head, landlord_margins=[.2]*3) if landlord else
           compose(actor, pair=head, margins=[.2]*6))
    save_policy_only(tmp_path/'policy.pt', mix, RULE, 139533, 0)
    restored, label = load_policy_from_path(tmp_path/'policy.pt', 'small_v1', torch.device('cpu'))
    assert 'P5-3 指定版' in label and digest(tmp_path/'policy.pt')[:10] in label
    reloaded = restored.landlord_pair if landlord else restored.pair
    assert reloaded.control is not None
    for x, y in zip(expected, predict(reloaded, data, report=True), strict=True):
        np.testing.assert_array_equal(x.detach().numpy(), y.detach().numpy())
