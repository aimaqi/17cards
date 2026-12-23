import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.audit_cooperation import verify_pairs
from ddz.cli.combine_team import compose
from ddz.cli.cooperation_data import action_blocks, collect, encode, encode_chunks, play, RULE, training_seed
from ddz.cli.inspect_pairs import first_swaps
from ddz.env.types import ActorBatch, CSR
from ddz.nn.cooperation import LANDLORD_GROUPS, PairNet, proposals, rerank
from ddz.nn.farmers import TeamPolicy, GROUPS, stages
from ddz.nn.landlord import stages as landlord_stages
from ddz.nn.model import Model, load_arch_config
from ddz.obs.csr import segment_owner
from ddz.train.arena import load_policy
from ddz.train.checkpoint import save_policy_only
from ddz.train.cooperation import examples


def test_non_overlapping_diagnostics():
    deals = np.array([41, 23, 23, 41, 53, 23])
    pos = np.array([23, 7, 9, 12, 11, 11])
    assert first_swaps(deals, pos, np.array([1, 0, 1, 1, 1, 1])).tolist() == [2, 3, 4]
    assert first_swaps(deals, pos, np.zeros(6)).size == 0


def test_forks_group_independent_games_without_splitting_rows():
    offsets = np.array([0, 26, 28, 35, 38, 40, 41, 43])
    rows = np.array([0, 2, 3, 4, 5, 6])
    assert [p.tolist() for p in action_blocks(offsets, rows, limit=10, max_rows=2)] == [
        [0], [2, 3], [4, 5], [6]]
    assert not list(action_blocks(offsets, rows[:0]))
    torch.set_num_threads(1)
    torch.manual_seed(703)
    base = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    pool = _ddz_cpp.EnvPool(2, 32, False)
    args = pool, base, 'cpu', None, 'self', 'fixed', 91, 12, 4
    small = collect(*args, compact=True, width=4)
    large = collect(*args, compact=True, width=4, fork_batch=60)
    assert small.keys() == large.keys()
    for name, value in small.items():
        torch.testing.assert_close(value, large[name])


def test_compact_excludes_external_and_forced_rows_and_limits_encoding():
    torch.set_num_threads(1)
    torch.manual_seed(442)
    actor = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    pool = _ddz_cpp.EnvPool(2, 6, False)
    ids = np.arange(12)
    seeds = [training_seed(int(i)) for i in ids]

    class External:
        @staticmethod
        def choose(b):
            assert b['public'][:, 3].all() and (np.diff(b['offsets']) > 1).all()
            return np.diff(b['offsets']).astype(np.int32)-1

    for auction in ('fixed', 'native'):
        args = (pool, seeds, ids, actor, 'cpu', External(), 'partner-adp', auction)
        expected = play(*args)
        compact = play(*args, compact=True)
        assert [r['picks'] for r in expected] == [r['picks'] for r in compact]
    b = pool.build_train_batch(True, 16, True)
    rows = np.flatnonzero((np.diff(b['offsets']) >= 2) & (b['public'][:,3] == 1))[:24]
    full = encode(actor, b, rows, 'cpu')
    chunked = encode_chunks(actor, b, rows, 'cpu', limit=13)
    for name in full:
        np.testing.assert_allclose(chunked[name], full[name], atol=1.e-3, rtol=1.e-3)


def test_ranked_legal_moves_do_not_cross_rows_or_lose_ties():
    class FakeScorer:
        width = 4
        landlord = True

        def __call__(self, h, cards, pub, recent, pair, gap):
            return pair[:, 1, 16].float(), None, None, None

    cards = torch.zeros((5,7,15), dtype=torch.uint8)
    pub = torch.zeros((5,109), dtype=torch.uint8)
    pub[:, [3,15]] = 1
    pub[:, 23] = 5
    pub[4, 15:17] = torch.tensor([0,1])
    obs = ActorBatch(cards, pub, torch.zeros((5,1,20), dtype=torch.uint8), torch.zeros((5,1), dtype=torch.bool))
    rec = torch.zeros((14,19), dtype=torch.uint8)
    rec[:,16] = torch.tensor([0,1,4,5,14,0,9,4,1,2,7,8,8,9])
    rec[10,18] = 5
    legal = CSR(rec, torch.tensor([0,5,6,9,12,14], dtype=torch.int32))
    base = torch.tensor([7.,7.,5.,4.,3.,1.,2.,5.,6.,3.,1.,4.,2.,4.])
    idx, score, eligible = proposals(FakeScorer(), torch.zeros(5,4), obs, legal, segment_owner(legal.offsets), base)
    assert idx[:3].tolist() == [[0,3],[5,5],[8,6]]
    assert score.tolist() == [5.,0.,9.,0.,0.] and eligible.tolist() == [True,False,True,False,False]
    new = rerank(base, idx, eligible, tied=torch.tensor([True,True,False,False,False]))
    assert new[:5].argmax() == 3 and new[6:9].argmax() == 0
    assert torch.equal(base[9:], new[9:])


@pytest.mark.parametrize('landlord', (False, True))
def test_wider_pairs_continue_with_same_teacher_and_check_rank(tmp_path, landlord):
    torch.set_num_threads(1)
    torch.manual_seed(111)
    base = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    farmers = PairNet(base.cfg.trunk_dim, width=3).eval()
    owner = PairNet(base.cfg.trunk_dim, landlord=True, width=4).eval()
    team = compose(base, pair=farmers, margins=[0.]*6, landlord_pair=owner, landlord_margins=[0.]*3,
                   certified_close=True)
    path = tmp_path/'wide.pt'
    save_policy_only(path, team, RULE, 139533, 10)
    restored, _ = load_policy(path, torch.device('cpu'))
    assert restored.pair.width == 3 and restored.landlord_pair.width == 4
    pool = _ddz_cpp.EnvPool(2, 8, False)
    data = collect(pool, base, 'cpu', None, 'self', 'fixed', 200, 16, 4,
                   landlord, width=4, continuation=restored, compact=True)
    phase, names = (landlord_stages, LANDLORD_GROUPS) if landlord else (stages, GROUPS)
    groups = dict(zip(names, torch.bincount(phase(data['public']), minlength=len(names)).tolist()))
    ranks = torch.bincount(data['choice_rank'], minlength=5)[2:].tolist()
    row = dict(rows=len(data['h']), start=200, deals=16, lineup='self', ranks=ranks,
               changed=int((data['rewards'][:,0]!=data['rewards'][:,1]).any(1).sum()), decisions=groups)
    assert min(ranks) > 0 and verify_pairs(data, row, pool, 16, landlord, 4) == row['rows']
    assert len(examples(data, landlord)['h']) == len(data['h'])
    with pytest.raises(ValueError, match='ranks'):
        verify_pairs(data, row, pool, 16, landlord, 2)
    data['choice_rank'][0] = 5
    with pytest.raises(ValueError, match='ranks'):
        verify_pairs(data, row, pool, 16, landlord, 4)
    data['down_target' if landlord else 'landlord_target'][0].zero_()
    with pytest.raises(ValueError, match='Auxiliary'):
        examples(data, landlord)
