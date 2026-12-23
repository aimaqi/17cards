from argparse import Namespace

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp
from ddz.bots import NeuralBot
from ddz.cli.advisor import load_policy_from_path
from ddz.cli.audit_landlord import inspect
from ddz.cli.bench_landlord import ARMS, OMIT, play, stage_bits, summarize
from ddz.cli.landlord_data import collect, episode_seed
from ddz.cli.train_landlord import batch_indices, fit, targets
from ddz.env.types import ActorBatch, CSR
from ddz.nn.landlord import LandlordPolicy, SCHEMA, stages
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import DEV_BASE, load_policy, replay
from ddz.train.checkpoint import save_policy_only


def policy():
    model = Model(load_arch_config('small_v1')).export_policy()
    # An untrained greedy bidder can decline all 64 redeals.
    with torch.no_grad():
        model.bid_head.fc2.weight.zero_()
        model.bid_head.fc2.bias.copy_(torch.tensor([0.,1.,1.,0.,1.,0.]))
    return model


def test_public_landlord_routing_and_search_logits():
    base = policy()
    model = LandlordPolicy(base).eval()
    pub = torch.zeros((7,109), dtype=torch.uint8)
    pub[range(7), [3,3,3,3,3,3,2]] = 1
    pub[range(7), [15,15,15,15,16,17,15]] = 1
    pub[range(7), [22,22,20,21,22,22,22]] = 1
    pub[1:4,26] = 2
    assert stage_bits(pub.numpy()).tolist() == [1,2,4,4,0,0,0]
    assert stages(pub)[:4].tolist() == [0,1,2,2]
    obs = ActorBatch(torch.ones((7,7,15),dtype=torch.uint8),pub,
                     torch.zeros((7,4,20),dtype=torch.uint8),torch.zeros((7,4),dtype=torch.bool))
    rec = torch.zeros((14,19),dtype=torch.uint8)
    rec[::2,0] = rec[::2,15] = 1
    rec[-2:, 15] = torch.tensor([19,20])
    legal = CSR(rec,torch.arange(0,15,2,dtype=torch.int32))
    model.mix[1] = 0.
    with torch.no_grad():
        old, belief = base(obs,legal)
        current, updated = model(obs,legal)
        assert torch.equal(belief, updated)
        assert torch.equal(current, model.act_logits(obs, legal))
        assert torch.equal(old[8:], current[8:])
        assert torch.equal(old[2:4],current[2:4])
        assert not torch.equal(old[:2],current[:2])
        assert not torch.equal(old[4:8],current[4:8])


def test_soft_labels_and_noncontiguous_rows():
    lengths = np.array([2,4,2])
    off, idx = batch_indices(np.array([2,0]), lengths.cumsum()-lengths, lengths)
    assert off.tolist() == [0,2,4] and idx.tolist() == [6,7,0,1]
    q = torch.tensor([[0.,2.],[2.,0.],[3.,3.],[3.,3.]])
    y = targets(q,torch.tensor(off),torch.tensor([0,0,1,1]),.75)
    torch.testing.assert_close(y,torch.tensor([.25,.75,.5,.5]))


class Teacher:
    def values(self, role, z, x):
        assert role == 'landlord'
        return x[:,-54:].sum(axis=1,dtype=np.float32)


def test_collect_and_fit_frozen_base(tmp_path):
    base = policy()
    seeds = [episode_seed(i) for i in range(128)]
    assert len(set(seeds)) == 128 and all(1 << 62 <= s < DEV_BASE for s in seeds)
    with pytest.raises(ValueError):
        episode_seed(-1)
    pool = _ddz_cpp.EnvPool(2,8,False)
    device = torch.device('cpu')
    parts = list(collect(pool, base,[Teacher(),Teacher()],device,0,16))
    data = {k:torch.cat([chunk[k] for chunk in parts]) for k in parts[0]}
    assert data['public'][:,3].all() and data['public'][:,15].all()
    assert (data['lengths'] > 1).all()
    before = {k:v.clone() for k,v in base.state_dict().items()}
    model = LandlordPolicy(base)
    args = Namespace(seed=1,batch=64,epochs=1,lr=.001,adp=.75)
    history = fit(model,data,device,args)
    assert sum(history[0]['counts']) == len(data['public'])
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    path = tmp_path/'test.pt'
    save_policy_only(path,base,'classic_rob_v1',1,100)
    raw = torch.load(path,weights_only=True)
    raw.update(schema=SCHEMA,model=model.state_dict())
    torch.save(raw,path)
    loaded, label = load_policy_from_path(path, 'large_v1',device)
    assert '地主专项' in label
    assert isinstance(NeuralBot(checkpoint_path=path,device='cpu').policy,LandlordPolicy)
    assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in model.state_dict().items())
    raw['model']['mix'][0] = float('nan')
    torch.save(raw,path)
    with pytest.raises(ValueError,match='Invalid landlord'):
        load_policy(path,device)


@pytest.mark.parametrize("arms",[list(ARMS),list(OMIT)])
def test_same_strategy_has_zero_change_and_replayable_matches(arms):
    base = policy()
    pool = _ddz_cpp.EnvPool(2,8,False)
    rows = list(play(pool,[DEV_BASE+3, DEV_BASE+4],base,base,base,torch.device('cpu'),arms,'fixed'))
    scores = []
    for group in rows:
        assert len({tuple(r['picks']) for r in group.values()}) == 1
        for table in group.values():
            replay(table,fixed_bidders=range(3))
        scores.append([r['reward'][r['landlord']] for r in group.values()])
    for item in summarize(scores,arms,10).values():
        assert item['score_change']['mean_diff'] == 0
        assert item['win_pp_change']['mean_diff'] == 0


def test_one_stage_reversion_first_divergence_in_correct_public_phase():
    from collections import Counter

    class FirstLegal:
        def choose(self,b):
            assert set(b) == {'cards','public','hist','mask','offsets','legal_rec'}
            assert b['public'][:,3].all()
            return np.zeros(len(b['public']),dtype=np.int32)

    base = policy()
    pool = _ddz_cpp.EnvPool(2,8,False)
    rows = play(pool,range(DEV_BASE,DEV_BASE+4),base,FirstLegal(),FirstLegal(),
                torch.device('cpu'),list(OMIT),'fixed')
    for cluster in rows:
        for name,table in cluster.items():
            phases = inspect(table,Counter())
            for i,(a,b) in enumerate(zip(table['picks'],cluster['all']['picks'])):
                if a != b:
                    assert phases[i] == name.removeprefix('without_')
                    break
