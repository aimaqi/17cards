
import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.cli.audit_cooperation import collect_logs, verify_pairs
from ddz.cli.cooperation_data import collect, training_seed, RULE
from ddz.nn.cooperation import PairNet
from ddz.nn.farmers import TeamPolicy, GROUPS, stages
from ddz.nn.model import Model, load_arch_config
from ddz.train.cooperation import examples, predict, loss


def test_collect_audits_checks_every_shard_once(tmp_path):
    manifest = dict(settings=dict(source='actor'),
                    shards=[dict(sha256=key, deals=9, rows=13, changed=4) for key in ('a', 'b')])
    paths = [tmp_path/'first', tmp_path/'last']
    for i, key in enumerate(('a', 'b')):
        paths[i].write_text(f'{i} {key} 13\n' + '{"shards":1,"pairs":13,"tables":26,"changed":4}\n')
    report = collect_logs(manifest, paths[::-1])
    assert report['pairs'] == 26 and report['sha256'] == ['a', 'b'] and report['deals'] == 18
    for invalid in (paths[:1], [paths[0]]*2):
        with pytest.raises(ValueError):
            collect_logs(manifest, invalid)
    manifest['shards'][1]['sha256'] = 'different'
    with pytest.raises(ValueError, match='differs'):
        collect_logs(manifest, paths)


def test_forced_prefix_validation_and_redeal():
    pool = _ddz_cpp.EnvPool(2, 4, False)
    specs = [_ddz_cpp.EpisodeSpec(i, training_seed(i), RULE, [0]*3) for i in range(8)]
    pool.reset_prefixes(specs, [[]]*8)
    first, = pool.gather_batches(True, 16)
    pool.reset_prefixes(specs, [[0,0,0]]*8)
    second, = pool.gather_batches(True, 16)
    assert second['public'][:,0].all()
    assert not second['mask'].any() and not np.array_equal(first['cards'],second['cards'])
    with pytest.raises(ValueError,match='double'):
        pool.reset_prefixes(specs, [[1,0,0,0]]*8)
    with pytest.raises(ValueError,match='out of range'):
        pool.reset_prefixes(specs, [[3]]*8)
    with pytest.raises(ValueError,match='slot'):
        pool.reset_prefixes(specs, [[]]*7)
    with pytest.raises(ValueError,match='slot'):
        pool.reset_prefixes(specs*2, [[]]*16)


def test_forks_replay_privacy_and_payout():
    torch.manual_seed(52)
    torch.set_num_threads(1)
    pool = _ddz_cpp.EnvPool(2, 16, False)
    cfg = load_arch_config('small_v1')
    team = TeamPolicy(Model(cfg).export_policy()).eval()
    data = collect(pool,team,'cpu',None,'self','native',20,32,6)
    groups = dict(zip(GROUPS,torch.bincount(stages(data['public']),minlength=6).tolist()))
    row = dict(rows=len(data['h']), start=20, deals=32, lineup='self',
               changed=int((data['rewards'][:,0]!=data['rewards'][:,1]).any(1).sum()), decisions=groups)
    assert min(groups.values())>0 and verify_pairs(data,row,pool,32)==row['rows']
    net = PairNet(cfg.trunk_dim).eval()
    b = examples(data)
    assert torch.equal(b['raw']*2,-data['rewards'].gather(2,
        ((data['seat']+data['public'][:,15:18].long().argmax(1))%3)[:,None,None].expand(-1,2,1)).squeeze(2))
    changed = dict(b,hand=torch.zeros_like(b['hand']), raw=-b['raw'], unit=b['unit']+1)
    for x,y in zip(predict(net,b),predict(net,changed)):
        assert torch.equal(x,y)
    cost,_ = loss(net,b)
    cost.backward()
    assert torch.isfinite(cost) and net.out.weight.grad.norm()>0 and net.belief.weight.grad.norm()>0
    data['traces'][0,0,0] ^= 1
    with pytest.raises(ValueError,match='prefix'):
        verify_pairs(data,row,pool,32)


def test_two_choices_ties_and_guarded_stages():
    from ddz.env.types import ActorBatch, CSR
    from ddz.nn.cooperation import proposals
    from ddz.obs.csr import segment_owner

    sizes = torch.tensor([3, 1, 2, 2, 2, 2], dtype=torch.int32)
    off = torch.cat((torch.zeros(1), sizes.cumsum(0))).int()
    cards = torch.zeros(6, 7, 15, dtype=torch.uint8)
    cards[:, 0, :3] = 1
    public = torch.zeros(6, 109, dtype=torch.uint8)
    public[:, 3] = 1
    public[:, 16] = 1
    public[:, 23] = 3
    public[2, 15:17] = torch.tensor([1, 0])
    public[3, :4] = torch.tensor([1, 0, 0, 0])
    hist = torch.zeros(6, 1, 20, dtype=torch.uint8)
    obs = ActorBatch(cards, public, hist, torch.zeros(6, 1, dtype=torch.bool))
    rec = torch.zeros(off[-1], 19, dtype=torch.uint8)
    rec[9, 18] = 3
    legal = CSR(rec, off)
    logits = torch.tensor([2., 2., 2., 4., 2., 3., 1., 2., 3., 1., -1., -5.])
    h = torch.zeros(6, 40)
    net = PairNet(40).eval()
    idx, score, ok = proposals(net, h, obs, legal, segment_owner(off), logits)
    assert idx.tolist() == [[0, 1], [3, 3], [5, 4], [7, 6], [8, 9], [10, 11]]
    assert ok.tolist() == [True, False, False, False, False, True]
    assert torch.isfinite(score).all()


def test_preference_updates_only_farmer():
    from ddz.train.preference import prepare, objective, evaluate_head, measure

    torch.manual_seed(24)
    torch.set_num_threads(1)
    team = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    data = prepare(collect(_ddz_cpp.EnvPool(2, 8, False), team, 'cpu', None, 'self', 'fixed', 66, 16, 3))
    n = len(data['h'])
    rows = torch.arange(n)
    off = torch.cat((torch.zeros(1, dtype=torch.long), data['lengths'].cumsum(0)))
    forward = evaluate_head(team.farmer_head, data, rows, off, torch.arange(len(data['rec'])))
    val, stats = objective(forward, data, rows, .25, .08, 1.)
    assert torch.isfinite(val) and stats[1] < 1e-5
    assert measure(forward, data, rows, .25, .08)[:, 0].sum() == n
    val.backward()
    assert team.farmer_head.score[-1].weight.grad.norm() > 0
    assert all(v.grad is None for name, v in team.named_parameters() if not name.startswith('farmer_head.'))


def test_reranking_preserves_other_legal_logits_and_breaks_ties():
    from ddz.nn.cooperation import rerank

    logits = torch.tensor([2., 2., 2., 4., 2., 1., -4., 3., 6., 0.])
    idx = torch.tensor([[0, 1], [3, 3], [4, 5], [8, 7]])
    chosen = torch.tensor([True, False, True, False])
    new = rerank(logits, idx, chosen)
    assert new.argmax() == logits.argmax()
    assert new[:3].argmax() == 1 and new[4:6].argmax() == 1
    assert new[0] == new[2] == 2. and new[3] == 4. and torch.equal(new[6:], logits[6:])
    assert logits[4] == 2. and logits[5] == 1.


def test_rank_model_from_stored_or_live_hand_plan():
    from ddz.nn.plans import plan_hands
    torch.manual_seed(52)
    torch.set_num_threads(1)
    team = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    b = examples(collect(_ddz_cpp.EnvPool(2, 8, False), team, 'cpu', None, 'self', 'fixed', 43, 16, 5))
    net = PairNet(team.cfg.trunk_dim, plans=True).eval()
    direct = predict(net, b)
    b['plan'] = plan_hands(b['cards'][:, :1]-b['pair'][:, :, :15]).short()
    for x, y in zip(predict(net, b), direct):
        assert torch.equal(x, y)
    loss(net, b)[0].backward()
    assert net.ranks.straights[0].weight.grad.norm() > 0


def test_landlord_forks_cover_every_opening_and_hide_other_hands():
    from ddz.nn.cooperation import LANDLORD_GROUPS
    from ddz.nn.landlord import stages as phase
    from ddz.cli.auction_data import training_seed as bid_seed

    torch.manual_seed(253)
    torch.set_num_threads(1)
    pool = _ddz_cpp.EnvPool(2, 16, False)
    actor = TeamPolicy(Model(load_arch_config('small_v1')).export_policy()).eval()
    ids = range(40, 72)
    assert {training_seed(i, True) for i in ids}.isdisjoint(
        {fn(i) for i in ids for fn in (bid_seed, training_seed)})
    data = collect(pool, actor, 'cpu', None, 'self', 'fixed', 40, 32, 5, landlord=True)
    public = data['public']
    counts = dict(zip(LANDLORD_GROUPS, torch.bincount(phase(public), minlength=3).tolist()))
    row = dict(rows=len(public), start=40, deals=32, lineup='self', decisions=counts,
               changed=int((data['rewards'][:, 0] != data['rewards'][:, 1]).any(1).sum()))
    assert sorted(data['deal'][phase(public)==0].tolist()) == list(ids) and min(counts.values()) > 0
    assert verify_pairs(data, row, pool, 32, landlord=True) == len(public)
    assert 'landlord_target' not in data and public[:, 15].all()
    with pytest.raises(ValueError, match='role'):
        examples(data)
    b = examples(data, landlord=True)
    assert torch.equal(b['raw']*2, data['rewards'].gather(2,
        data['seat'][:, None, None].expand(-1, 2, 1)).squeeze(-1))
    net = PairNet(actor.cfg.trunk_dim, plans=True, landlord=True).eval()
    changed = dict(b, hand=torch.zeros_like(b['hand']), raw=-b['raw'], unit=b['unit']+1)
    for x,y in zip(predict(net,b), predict(net,changed)):
        assert torch.equal(x, y)
    cost, _ = loss(net,b)
    cost.backward()
    assert torch.isfinite(cost) and net.out.weight.grad.norm() > 0 and net.belief.weight.grad.norm() > 0
    data['down_target'][0, 0] ^= 1
    with pytest.raises(ValueError, match='auxiliary'):
        verify_pairs(data, row, pool, 32, landlord=True)
