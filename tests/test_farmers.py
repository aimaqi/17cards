from argparse import Namespace
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.bots import NeuralBot
from ddz.cli.advisor import farmer_context, load_policy_from_path
from ddz.cli.audit_farmers import inspect
from ddz.cli.bench_farmers import OMIT, SEATS, play, retain_baseline
from ddz.cli.landlord_data import collect, episode_seed
from ddz.cli.train_landlord import fit
from ddz.env.types import Action, ActionKind, ActorBatch, CSR
from ddz.nn.farmers import TeamPolicy, stages, last_two
from ddz.nn.landlord import LandlordPolicy
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import DEV_BASE, load_policy
from ddz.train.checkpoint import save_policy_only


def frozen():
    p = Model(load_arch_config('small_v1')).export_policy()
    with torch.no_grad():
        p.bid_head.fc2.weight.zero_()
        p.bid_head.fc2.bias.copy_(torch.tensor([0.,1.,1.,0.,1.,0.]))
    return LandlordPolicy(p).eval()


def example():
    p = torch.zeros((8,109),dtype=torch.uint8)
    p[:7,3] = p[7,2] = 1
    p[:3,17] = p[3:6,16] = p[6,15] = p[7,17] = 1
    p[range(8),[22,21,20,22,20,21,22,22]] = 1
    p[:,23:26] = torch.tensor([12,4,2])
    obs = ActorBatch(torch.ones((8,7,15),dtype=torch.uint8),p,
                     torch.zeros((8,6,20),dtype=torch.uint8),torch.zeros((8,6),dtype=torch.bool))
    rec = torch.zeros((16,19),dtype=torch.uint8)
    rec[::2,0] = rec[::2,15] = rec[::2,18] = 1
    rec[-2:,15] = torch.tensor([19,20])
    return obs,CSR(rec,torch.arange(0,17,2,dtype=torch.int32))


def test_seats_after_a_pass_and_frozen_outputs():
    obs,legal = example()
    assert stages(obs.public)[:6].tolist() == list(range(6))
    base = frozen()
    model = TeamPolicy(base).eval()
    with torch.no_grad():
        original, belief = base(obs,legal)
        logits, updated = model(obs,legal)
        assert torch.equal(belief,updated)
        assert torch.equal(original[12:],logits[12:])
        assert torch.equal(logits,model.act_logits(obs,legal))
        for group in range(6):
            model.farmer_mix[group] = 0
            routed = model.act_logits(obs,legal)
            assert torch.equal(routed[2*group:2*group+2],original[2*group:2*group+2])
            assert torch.equal(routed[2*group+2:],logits[2*group+2:])


def test_recent_events_preserve_pass_and_ignore_padding():
    obs,_ = example()
    for j in range(7):
        obs.mask[j,:j] = True
        obs.hist[j,:,0] = torch.arange(1,7)
    obs.hist[4,3,0] = 0
    assert last_two(obs)[:7,:,0].tolist() == [[0,0],[0,1],[1,2],[2,3],[3,0],[4,5],[5,6]]
    short = ActorBatch(obs.cards,obs.public,obs.hist[:,3:],obs.mask[:,3:])
    assert torch.equal(last_two(obs)[5:7], last_two(short)[5:7])
    empty = ActorBatch(obs.cards,obs.public,obs.hist[:,:0],obs.mask[:,:0])
    assert not last_two(empty).any()


def test_public_messages_and_forced_pass():
    obs,_ = example()
    skip = Action.simple(ActionKind.PASS)
    card = Action.simple(ActionKind.SINGLE)
    for i in range(6):
        view = SimpleNamespace(public=obs.public[i].numpy())
        result = farmer_context(view,[skip,card],card)
        assert ('地主下家' if i<3 else '地主上家') in result
        assert ('主动领出','压地主','接队友的牌')[i%3] in result
        if i%3 == 2:
            assert '给队友让牌' in farmer_context(view,[skip,card],skip)
            assert '无牌可压' in farmer_context(view,[skip],skip)
    assert not farmer_context(SimpleNamespace(public=obs.public[6].numpy()),[card],card)


def test_directional_ablation():
    names = list(OMIT)
    phase = np.array([2,5,1,2,5,4,2,5])
    arms = np.array([names.index('old_give')]*4 + [names.index('old_take')]*4)
    passed = np.array([False,True,False,False,True,True,False,True])
    new = np.array([True,False,True,False,False,False,True,True])
    assert np.flatnonzero(retain_baseline(names,arms,phase,passed,new)).tolist() == [0,4]


class Teacher:
    def values(self, role,z,x):
        assert role in ('landlord_down','landlord_up')
        return x[:,-54:].sum(1,dtype=np.float32)


def test_farmers_only_learning_and_export(tmp_path):
    dev = torch.device('cpu')
    assert not {episode_seed(i) for i in range(32)} & {episode_seed(i,True) for i in range(32)}
    pool = _ddz_cpp.EnvPool(2,8,False)
    base = frozen()
    chunks = list(collect(pool,base,[Teacher(),Teacher()],dev,0,16,True))
    data = {k:torch.cat([r[k] for r in chunks]) for k in chunks[0]}
    assert data['public'][:,3].all() and not data['public'][:,15].any()
    assert data['recent'].shape == (len(data['h']),2,15)
    model = TeamPolicy(base)
    before = {k:v.clone() for k,v in model.state_dict().items()}
    fit(model,data,dev,Namespace(seed=4,epochs=1,batch=32,adp=.75,lr=.001))
    changed = [k for k,v in model.state_dict().items() if not torch.equal(v,before[k])]
    assert changed and all(k.startswith('farmer_head.') for k in changed)
    path = tmp_path/'test.pt'
    save_policy_only(path,base,'classic_rob_v1',1,100)
    raw = torch.load(path,weights_only=True)
    raw.update(schema=model.schema,model=model.state_dict())
    torch.save(raw,path)
    pol,label = load_policy_from_path(path,'small_v1',dev)
    assert isinstance(pol,TeamPolicy) and '双农' in label
    assert isinstance(NeuralBot(checkpoint_path=path,device='cpu').policy,TeamPolicy)
    raw['model']['farmer_mix'][0] = float('nan')
    torch.save(raw,path)
    with pytest.raises(ValueError):
        load_policy(path,dev)


@pytest.mark.parametrize('arms',[SEATS, OMIT])
def test_identical_control(arms):
    base = frozen()
    pool = _ddz_cpp.EnvPool(2,8,False)
    for cluster in play(pool,range(DEV_BASE, DEV_BASE+2),base,base,base,torch.device('cpu'),arms,'fixed'):
        assert len({tuple(row['picks']) for row in cluster.values()}) == 1
        for row in cluster.values():
            inspect(row,Counter())


def test_cover_uses_public_bounds_and_only_overrides_dangerous_moves():
    from ddz.nn.farmers import cover_finish

    # A single 9 on the table, an unseen 10 and a joker. Legal choices are
    # pass, 10, ace and bomb. Last rank at index 13 denotes the small joker.
    cards = torch.zeros(6,7,15,dtype=torch.uint8)
    cards[:,6,[7,13]] = 1
    cards[1:4,4,7] = 1
    cards[3,2,7] = 1  # exposed bottom card was already played
    pub = torch.zeros(6,109,dtype=torch.uint8)
    pub[:,[3,16,21,24,77,97]] = 1
    pub[:,23] = 8
    pub[2,97] = 0
    pub[2,99] = 1  # teammate's jack already beats all possible remaining singles
    pub[4,16] = 0
    pub[4,17] = 1
    pub[5,23] = 1
    rec = torch.zeros(4,19,dtype=torch.uint8)
    rec[:,15:17] = torch.tensor([[0,15],[1,7],[1,11],[13,2]])
    rec[:,18] = torch.tensor([0,1,1,4])
    owner = torch.arange(6).repeat_interleave(4)
    def blocked(bombs):
        scores = cover_finish(cards,pub,rec.repeat(6,1),owner,torch.zeros(24),bombs)
        return (scores.reshape(-1,4)<0).int().tolist()
    assert blocked(True) == [[1,1,1,0],[1,0,0,0],[0,0,0,0],[1,1,1,0],[0,0,0,0],[1,0,0,0]]
    assert blocked(False)[0] == [0]*4


def test_cover_pairs_rocket_and_no_forced_change():
    from ddz.nn.farmers import cover_finish

    cards = torch.zeros(4,7,15,dtype=torch.uint8)
    cards[:,6,10] = 2
    cards[1,6,13:15] = 1
    cards[2,6,12] = 2
    cards[3,6,10] = 1
    pub = torch.zeros(4,109,dtype=torch.uint8)
    pub[:,[3,16,20]] = 1
    pub[:,23:25] = torch.tensor([8,2])
    rec = torch.zeros(3,19,dtype=torch.uint8)
    rec[:,15:17] = torch.tensor([[0,15],[2,6],[2,11]])
    rec[:,18] = torch.tensor([0,2,2])
    score = cover_finish(cards,pub,rec.repeat(4,1),torch.arange(4).repeat_interleave(3),
                         torch.zeros(12),True)
    assert (score.reshape(4,3)<0).int().tolist() == [[1,1,0],[0,0,0],[0,0,0],[0,0,0]]
