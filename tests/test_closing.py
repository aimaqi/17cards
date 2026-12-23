from functools import lru_cache
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.audit_chain import allowed, explore
from ddz.cli.audit_closing import ceiling, check, certificates
from ddz.cli.advisor import closing_context
from ddz.cli.combine_team import compose
from ddz.env.rules import parse_cards_text
from ddz.env.types import Action
from ddz.nn.farmers import TeamPolicy
from ddz.nn.model import Model, load_arch_config
from ddz.nn.rocket import exposure
from ddz.nn.closing import can_wait, intervene
from ddz.nn.rocket_follow import offer
from ddz.train.arena import greedy, load_policy
from ddz.train.checkpoint import save_policy_only

RULE = 'classic_rob_v1'


def observation(own, others, sizes, *, landlord=0, bottom=None, table=bytes(19)):
    cards = np.zeros((1, 7, 15), np.uint8)
    cards[0, 0], cards[0, 6] = own, others
    if bottom is not None:
        cards[0, 4] = bottom
    pub = np.zeros((1, 109), np.uint8)
    pub[0, [3, 4, 15+landlord, 22, 38, 40, 43, 46]] = 1
    pub[0, 23:26] = [sum(own), *sizes]
    assert sum(others) == sum(sizes)
    rec = _ddz_cpp.generate_legal_play_moves(own, table, not table[15], RULE)
    return dict(cards=cards, public=pub, hist=np.zeros((1, 1, 20), np.uint8),
                mask=np.zeros((1, 1), bool), legal_rec=rec, offsets=np.array([0, len(rec)], np.int32))


def test_bomb_first_beats_immediate_finish_and_survives_export(tmp_path):
    b = observation(parse_cards_text('333344'), parse_cards_text('55678TJQ'), [4, 4])
    rec = b['legal_rec']
    assert (rec[:, 18] == 6).any()
    mask = certificates(b)
    assert rec[mask.astype(bool), 15].tolist() == [13]
    team = TeamPolicy(Model(load_arch_config('small_v1')).export_policy())
    actor = compose(team, certified_close=True)
    save_policy_only(tmp_path/'closing.pt', actor, RULE, 139533, 20)
    deployed, _ = load_policy(tmp_path/'closing.pt', torch.device('cpu'))
    move = greedy(deployed, b, 'cpu', False, False)[0]
    assert deployed.certified_close and rec[move, 15] == 13
    assert team.schema == 'ddz_team_v1'


def test_known_landlord_cards_can_rule_out_bombs():
    own, rest = parse_cards_text('XDA'), parse_cards_text('444456')
    b = observation(own, rest, [2, 4], landlord=1)
    assert not certificates(b).any()
    b = observation(own, rest, [2, 4], landlord=1, bottom=parse_cards_text('44'))
    assert certificates(b).any()
    b['public'][0, 4] = 0
    assert not certificates(b).any()  # Different rules without a first caller.
    with pytest.raises(ValueError, match='offsets'):
        certificates(dict(b, offsets=np.array([1, 2], np.int32)))


@pytest.mark.parametrize('hand,other,kind', [('34D', '56789A', 1), ('34KKKK', '56789A', 1),
                                              ('3344AA', '55667788', 2)])
def test_recover_after_both_opponents_can_play(tmp_path, hand, other, kind):
    unseen = parse_cards_text(other)
    b = observation(parse_cards_text(hand), unseen, [len(other)//2]*2)
    # Never give the farmers a chance to break a potential spring.
    assert not certificates(b, recapture=True).any()
    b['public'][0, 26:29] = [3, 1, 2]
    assert not certificates(b).any()
    moves = b['legal_rec'][certificates(b, recapture=True).astype(bool)]
    assert moves[:, 15:17].tolist() == [[kind, 0], [kind, 1]]
    with pytest.raises(ValueError, match='outside bombs'):
        certificates(b, True, True)
    team = TeamPolicy(Model(load_arch_config('small_v1')).export_policy())
    with pytest.raises(ValueError, match='certified'):
        compose(team, recapture=True)
    actor = compose(team, certified_close=True, recapture=True)
    save_policy_only(tmp_path/'recover.pt', actor, RULE, 139533, 20)
    deployed, _ = load_policy(tmp_path/'recover.pt', torch.device('cpu'))
    move = greedy(deployed, b, 'cpu', False, False)[0]
    assert deployed.recapture and certificates(b, recapture=True)[move]
    view = SimpleNamespace(cards=b['cards'][0], public=b['public'][0])
    legal = [Action.from_array(a) for a in b['legal_rec']]
    assert not closing_context(view, legal, legal[move], False)
    assert '夺回牌权' in closing_context(view, legal, legal[move], True)
    other = np.flatnonzero(~certificates(b, recapture=True).astype(bool))[0]
    assert not closing_context(view, legal, legal[other], True)


def test_no_recapture_against_equal_stop_immediate_exit_bomb_or_anti_spring():
    for hand, other, sizes in [('34A', '56789A', [3, 3]), ('34D', '56789A', [1, 5]),
                               ('34D', '555578', [4, 2]), ('3344AA', '556677AA', [4, 4]),
                               ('3344AA', '55667788', [6, 2])]:
        b = observation(parse_cards_text(hand), parse_cards_text(other), sizes)
        b['public'][0, 26:29] = [3, 1, 2]
        assert not certificates(b, recapture=True).any()
    for seat in (1, 2):
        b = observation(parse_cards_text('34D'), parse_cards_text('56789A'), [3, 3], landlord=seat)
        b['public'][0, 26+seat] = 1
        assert not certificates(b, recapture=True).any()
        b['public'][0, 26+seat] = 2
        assert certificates(b, recapture=True).sum() == 2


def test_airplane_and_safety_against_hidden_rocket():
    hand = parse_cards_text('33344455')
    b = observation(hand, parse_cards_text('67TA'), [2, 2])
    chosen = b['legal_rec'][certificates(b).astype(bool)]
    assert len(chosen) and tuple(chosen[0, [15, 18]]) == (9, 8)
    assert not certificates(observation(hand, parse_cards_text('7AXD'), [2, 2])).any()


def test_landlord_counterbomb_is_optional_only_if_it_cannot_be_too_late(tmp_path):
    own = parse_cards_text('555667777')
    unseen = parse_cards_text('333444468899222D')
    b = observation(own, unseen, [7, 9])
    rec = b['legal_rec']
    # Preserve a possible spring. Once a farmer has played we can also lead
    # 55566, then cover either farmer's 4444 with 7777.
    assert rec[allowed(b).astype(bool), 15].tolist() == [13]
    b['public'][0, 26:29] = [3, 1, 2]
    assert rec[allowed(b, 1).astype(bool), 15].tolist() == [13]
    mask = allowed(b).astype(bool)
    assert {5, 13} <= set(rec[mask, 15])
    view = SimpleNamespace(cards=b['cards'][0], public=b['public'][0])
    legal = [Action.from_array(a) for a in rec]
    lead = next(a for a in legal if a.kind == 5 and a.raw[3] == 2)
    assert '反炸' in closing_context(view, legal, lead, True, 2)
    assert not closing_context(view, legal, lead, True, 1)
    for sizes in ([4, 12], [11, 5]):
        b['public'][0, 24:26] = sizes
        assert not allowed(b)[legal.index(lead)]
        assert 13 in rec[allowed(b).astype(bool), 15]
    for seat in (1, 2):
        farmer = observation(own, unseen, [7, 9], landlord=seat)
        farmer['public'][0, 26:29] = [3, 3, 3]
        np.testing.assert_array_equal(allowed(farmer), certificates(farmer, recapture=True))
    team = TeamPolicy(Model(load_arch_config('small_v1')).export_policy())
    with pytest.raises(ValueError, match='recapture'):
        compose(team, certified_close=True, landlord_chain=2)
    actor = compose(team, certified_close=True, recapture=True, landlord_chain=2)
    save_policy_only(tmp_path/'chain.pt', actor, RULE, 139533, 0)
    deployed, _ = load_policy(tmp_path/'chain.pt', torch.device('cpu'))
    assert deployed.landlord_chain == 2
    b['public'][0, 24:26] = [7, 9]
    assert mask[greedy(deployed, b, 'cpu', False, False)[0]]


def test_rocket_offer_extends_midgame_but_blocks_last_four_and_preserves_spring(tmp_path):
    own = parse_cards_text('333355XD')
    unseen = parse_cards_text('444467899TTJQKKAA2')
    b = observation(own, unseen, [8, 10])
    rec, p = b['legal_rec'], b['public'][0]
    assert not allowed(b, 3).any()  # Still eligible for a spring.
    p[26:29] = [2, 1, 1]
    p[35], p[41], p[44] = 2, 1, 1
    assert exposure(b['public']).tolist() == [24]
    assert not allowed(b, 2).any()
    mask = allowed(b, 3).astype(bool)
    assert rec[mask, 15:17].tolist() == [[13, 0]]
    view = SimpleNamespace(cards=b['cards'][0], public=p)
    legal = [Action.from_array(a) for a in rec]
    offer = legal[np.flatnonzero(mask)[0]]
    text = closing_context(view, legal, offer, True, 3)
    assert '保留火箭' in text and '96' in text
    base = TeamPolicy(Model(load_arch_config('small_v1')).export_policy())
    team = compose(base, certified_close=True, recapture=True, landlord_chain=3)
    save_policy_only(tmp_path/'rocket.pt', team, RULE, 139533, 0)
    deployed, _ = load_policy(tmp_path/'rocket.pt', torch.device('cpu'))
    assert deployed.landlord_chain == 3
    assert mask[greedy(deployed, b, 'cpu', False, False)[0]]
    for sizes in ([4, 14], [14, 4]):
        p[24:26] = sizes
        assert not allowed(b, 3)[legal.index(offer)]
    for seat in (1, 2):
        farmer = observation(own, unseen, [8, 10], landlord=seat)
        farmer['public'][0, 26:29] = [2, 2, 2]
        np.testing.assert_array_equal(allowed(farmer, 3), allowed(farmer, 2))


def test_rocket_routes_recover_after_single_and_double_overbomb_and_two_passes():
    # One actual split with two stronger bombs. Exercise each farmer alone,
    # both together, and both passing. Recompute the policy at each turn.
    hand = parse_cards_text('333355XD')
    down, up = map(parse_cards_text, ['4444A789T', '666677JQK'])
    state = observation(hand, down+up, [9, 9])
    state['public'][0, 26:29] = [2, 1, 1]
    root, = state['legal_rec'][allowed(state, 3).astype(bool)]
    assert root[15] == 13
    seen = set()
    for x in _ddz_cpp.generate_legal_play_moves(down, root.tobytes(), False, RULE):
        for y in _ddz_cpp.generate_legal_play_moves(up, (x if x[15] else root).tobytes(), False, RULE):
            d, u = down-x[:15], up-y[:15]
            top = y if y[15] else x
            seen.add((int(x[15]), int(y[15])))
            b = observation(hand-root[:15], d+u, [sum(d), sum(u)], table=top.tobytes())
            b['public'][0, 22] = int(not top[15])
            b['public'][0, 26:29] = [3, 1, 1]
            choices = b['legal_rec'][allowed(b, 3).astype(bool)]
            assert 14 in choices[:, 15]
            assert not choices[:, 13:15][choices[:, 15] != 14].any()
            finish = observation(parse_cards_text('55'), d+u, [sum(d), sum(u)])
            finish['public'][0, 37] = 1
            finish['cards'][0, 1, 13:] = 1
            assert finish['legal_rec'][allowed(finish, 3).astype(bool), 15].tolist() == [2]
    assert seen == {(0, 0), (0, 13), (13, 0), (13, 13)}


def test_rocket_does_not_offer_a_pair_to_a_farmer_who_might_go_out():
    hand, unseen = map(parse_cards_text, ['3355XD', '444467899TTJQKKAA2'])
    for sizes in ([2, 16], [16, 2], [8, 10]):
        b = observation(hand, unseen, sizes)
        b['public'][0, 26:29] = [2, 1, 1]
        chosen = b['legal_rec'][allowed(b, 3).astype(bool)]
        assert (2 in chosen[:, 15]) == (2 not in sizes)


def test_offer_requires_both_passes_and_each_overbomb_to_leave_a_finish():
    unseen = parse_cards_text('444466667789TJQKAA')
    for hand, possible in [('333355XD', True), ('333359XD', False)]:
        b = observation(parse_cards_text(hand), unseen, [9, 9])
        cards, p = b['cards'][0], b['public'][0]
        p[26:29] = [3, 1, 2]
        assert offer(cards, p, 0) == possible
        p[24:26] = [14, 4]
        assert not offer(cards, p, 0)


def test_recover_with_pairs_after_rocket_when_one_farmer_has_a_single():
    seed = 9223372037629786723
    prefix = [0, 1, 0, 0, 0, 1, 11, 0, 4, 1, 0, 1, 0, 0, 23, 0, 0, 0, 3, 0, 1, 1, 0,
              1, 3, 0, 0, 6, 0, 1, 0, 0, 0]
    pool = _ddz_cpp.EnvPool(2, 256, False)
    pool.reset_prefixes([_ddz_cpp.EpisodeSpec(0, seed, RULE, [0]*3)], [prefix])
    b, = pool.gather_batches(False, 1)
    assert b['public'][0, 23:26].tolist() == [8, 17, 1]
    assert not allowed(b, 3).any()
    assert allowed(b, 5)[6] and b['legal_rec'][6, 15] == 14
    assert not allowed(b, 5)[0]
    assert ceiling(b['cards'], b['public']).tolist() == [16]
    assert explore(pool, [(seed, prefix+[6], 2, 16)], 5, batch=256) > 1


@pytest.mark.parametrize('seed,prefix', [
    (9223372037621778441, [1, 0, 1, 1, 0, 1, 0, 11, 0, 1, 1, 1, 0, 4, 0, 1]),
    (9223372037621848491, [1, 0, 1, 1, 1, 0, 1, 121, 0, 1]),
])
def test_expensive_pass_only_when_no_farmer_can_finish_before_next_turn(seed, prefix):
    pool = _ddz_cpp.EnvPool(1, 1, False)
    pool.reset_prefixes([_ddz_cpp.EpisodeSpec(0, seed, RULE, [0]*3)], [prefix])
    b, = pool.gather_batches(False, 1)
    cards, p = b['cards'][0], b['public'][0]
    assert allowed(b, 4).tolist() == [0, 1]
    assert allowed(b, 5).tolist() == [1, 1]
    # With both farmers still long and no own quad, the final profile
    # defers to the previous policy instead of forcing any rocket line.
    np.testing.assert_array_equal(allowed(b, 6), allowed(b, 2))
    view = SimpleNamespace(cards=cards, public=p)
    moves = [Action.from_array(a) for a in b['legal_rec']]
    assert '可先不出' in closing_context(view, moves, moves[0], True, 5)
    assert not closing_context(view, moves, moves[0], True, 4)
    assert can_wait(cards, p)
    p[24] = 4
    assert not can_wait(cards, p)
    p[24:26] = [12, 1]
    assert not can_wait(cards, p)
    p[24:26] = [4, 13]
    p[19:23], p[29:32] = [0, 1, 0, 0], [0, 1, 0]
    assert not can_wait(cards, p)


def test_rocket_opportunity_scope_survives_played_quad_and_does_not_touch_farmers():
    own = parse_cards_text('333355XD')
    unseen = parse_cards_text('444467899TTJQKKAA2')
    b = observation(own, unseen, [8, 10])
    b['public'][0, 26:29] = [1, 2, 1]
    assert intervene(b['cards'], b['public'])[0]
    assert b['legal_rec'][allowed(b, 6).astype(bool), 15].tolist() == [13]
    after = observation(parse_cards_text('55XD'), unseen, [8, 10])
    after['public'][0, 26:29] = [2, 2, 1]
    assert not intervene(after['cards'], after['public'])[0]
    after['cards'][0, 1, 0] = 4
    assert intervene(after['cards'], after['public'])[0]
    assert 14 in after['legal_rec'][allowed(after, 6).astype(bool), 15]
    for seat in (1, 2):
        f = observation(own, unseen, [8, 10], landlord=seat)
        assert not intervene(f['cards'], f['public'])[0]
        np.testing.assert_array_equal(allowed(f, 6), allowed(f, 2))


def test_rocket_mixed_batch_matches_individual_masks():
    pool = _ddz_cpp.EnvPool(2, 128, False)
    pool.reset_prefixes([_ddz_cpp.EpisodeSpec(i, 610000+i, RULE, [0]*3) for i in range(256)],
                        [[1, 1, 0, 1, 1, 0, 1]]*256)
    b, = pool.gather_batches(False, 1)
    assert 0 < intervene(b['cards'], b['public']).sum() < len(b['cards'])
    expected = []
    for i, (lo, hi) in enumerate(zip(b['offsets'], b['offsets'][1:])):
        single = dict(cards=b['cards'][i:i+1], public=b['public'][i:i+1],
                      legal_rec=b['legal_rec'][lo:hi], offsets=np.array([0, hi-lo]))
        expected.append(allowed(single, 6))
    np.testing.assert_array_equal(allowed(b, 6), np.concatenate(expected))


@pytest.mark.parametrize('other', ['55556789', '55556789XD', 'AAAA6789TJ'])
def test_no_chain_when_farmer_can_exit_or_counterbomb(other):
    b = observation(parse_cards_text('34KKKK'), parse_cards_text(other), [len(other)//2]*2)
    b['public'][0, 26:29] = [3, 1, 2]
    assert not allowed(b).any()


@pytest.mark.parametrize('hand,other', [('3452D', '667788'), ('34KKKK', '55556789TJ')])
def test_chain_for_every_hidden_split_and_all_replies(hand, other):
    own, unseen = parse_cards_text(hand), parse_cards_text(other)
    size = len(other)//2
    b = observation(own, unseen, [size, size])
    assert not allowed(b).any()
    b['public'][0, 26:29] = [3, 1, 2]
    assert not certificates(b, recapture=True).any()
    assert [1, 0] in b['legal_rec'][allowed(b).astype(bool), 15:17].tolist()

    @lru_cache(None)
    def visit(a, d, u, table):
        # Generate replies independently from the actual hands of each
        # split, feeding only the sum back into the landlord's policy.
        landlord, down, up = (np.frombuffer(x, np.uint8) for x in (a, d, u))
        obs = observation(landlord, down+up, [sum(down), sum(up)], table=table)
        obs['public'][0, 26:29] = [3, 1, 2]
        obs['public'][0, 22] = int(not table[15])
        moves = obs['legal_rec']
        if len(moves) > 1:
            moves = moves[allowed(obs).astype(bool)]
        assert len(moves) and moves[:, 15].all()
        for move in moves:
            left = landlord-move[:15]
            assert move[15] == 13 or not move[:15][landlord == 4].any()
            if not left.any():
                continue
            for x in _ddz_cpp.generate_legal_play_moves(down, move.tobytes(), False, RULE):
                first = down-x[:15]
                assert first.any()
                target = x if x[15] else move
                for y in _ddz_cpp.generate_legal_play_moves(up, target.tobytes(), False, RULE):
                    last = up-y[:15]
                    assert last.any()
                    top = y if y[15] else x
                    visit(left.tobytes(), first.tobytes(), last.tobytes(), top.tobytes())

    for counts in product(*(range(int(n)+1) for n in unseen)):
        if sum(counts) == size:
            down = np.array(counts, np.uint8)
            visit(own.tobytes(), down.tobytes(), (unseen-down).tobytes(), bytes(19))
    assert visit.cache_info().misses > 1


def test_guaranteed_line_with_smaller_bombs_is_separate_from_maximum_score():
    hand = parse_cards_text('KKKK33')
    lower = observation(hand, parse_cards_text('6666AJ'), [4, 2])
    assert not certificates(lower).any()
    assert lower['legal_rec'][certificates(lower, True).astype(bool), 15].tolist() == [13]
    for reply in ('AAAA67', '6666XD'):
        assert not certificates(observation(hand, parse_cards_text(reply), [4, 2]), True).any()
    # The last pair may be beaten in isolation but wins immediately.
    final = observation(parse_cards_text('33'), parse_cards_text('6666AJ'), [4, 2])
    assert final['legal_rec'][certificates(final, True).astype(bool), 15].tolist() == [2]
    # A second, vulnerable bomb must not be used as a forced nonfinal lead.
    multi = observation(parse_cards_text('KKKK333344'), parse_cards_text('6666AJ'), [4, 2])
    assert not certificates(multi, True).any()


def test_every_nonterminal_certificate_forces_both_players_to_pass():
    rng = np.random.default_rng(17021)
    deck = np.repeat(np.arange(15), [4]*13+[1, 1])
    tested = 0
    for _ in range(1300):
        others = rng.integers(1, 7, 2)
        sizes = [rng.integers(2, 11), *others]
        cards = rng.permutation(deck)
        split = np.split(cards, np.cumsum(sizes))
        a, b, c = [np.bincount(part, minlength=15).astype(np.uint8) for part in split[:3]]
        state = observation(a, b+c, others)
        for move in state['legal_rec'][certificates(state).astype(bool)]:
            if np.array_equal(move[:15], a):
                continue
            for hand in (b, c):
                replies = _ddz_cpp.generate_legal_play_moves(hand, move.tobytes(), False, RULE)
                assert replies[:, 15].tolist() == [0]
            left = observation(a-move[:15], b+c, others)
            assert len(left['legal_rec']) == 1 or certificates(left).any()
            tested += 1
    assert tested >= 100


def test_replay_payout_for_all_branches_of_a_full_game():
    rng = np.random.default_rng(5210)
    pool = _ddz_cpp.EnvPool(4, 32, False)
    specs = [_ddz_cpp.EpisodeSpec(i, 100000+i, RULE, [0]*3) for i in range(128)]
    pool.reset_prefixes(specs, [[1, 1, 0, 1, 1, 0, 1]]*128)
    while not pool.is_done():
        b, = pool.gather_batches(False, 1)
        picks = rng.integers(np.diff(b['offsets']), dtype=np.int32)
        pool.step_batches(b['slot_ids'], b['seats'], picks, np.zeros(len(picks), np.float32))
    records = pool.episode_results()
    stats = check(records, pool, 128, all_moves=True)
    assert stats['verified'] >= 100
    contested = check(records, pool, 128, all_moves=True, recapture=True)
    assert contested['verified_lines'] > contested['verified'] > 0
