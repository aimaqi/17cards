"""P4-8 behavior, training split, risk preference and independent challenge tests."""
from dataclasses import replace
import json
import numpy as np
import pytest
import torch

from ddz.cli.bench_search import replay
from ddz.cli.fit_matchup import objective
from ddz.cli.matchup_champion import commit, current, gate, profile
from ddz.cli.matchup_data import seeds_for
from ddz.cli.search_labels import select
from ddz.env.types import ActionKind, Phase
from ddz.eval.assets import digest
from ddz.nn.matchup import MatchupNet, RISK, SCHEMA, TEAMS, behavior
from ddz.nn.model import Model, load_arch_config
from ddz.nn.response import actor_key
from ddz.search import deadline
from ddz.search.deadline import SearchPolicy, load_search_profile


def test_seed_groups_share_only_the_common_deals():
    sets = [set(seeds_for(0, i, t, 32)) for i in range(3) for t in range(3)]
    assert len(set.union(*sets)) == 3*(8+3*24)
    for i, left in enumerate(sets):
        for j, right in enumerate(sets[:i]):
            assert len(left & right) == (8 if i//3 == j//3 else 0)
    assert all(1 << 62 <= s < 1 << 63 for s in set.union(*sets))


def test_history_tracks_facing_and_ignores_bids_and_padding():
    hist = np.zeros((1, 9, 20), np.uint8)
    hist[0, :, 15] = [16, 1, 0, 1, 0, 0, 2, 0, 13]
    hist[0, :, 19] = [1, 0, 1, 2, 0, 1, 2, 0, 1]
    mask = np.arange(9)[None] < 8
    result = behavior(hist, mask)
    assert result.shape == (1, 2, 54)
    assert np.allclose(result, behavior(hist[:, 1:8], mask[:, 1:8]))
    assert np.allclose(np.expm1(result[0, :, 0]), [2, 2])
    # Downstream passed once on the landlord and once on the partner.
    assert np.allclose(np.expm1(result[0, 0, [18, 22, 26]]), [1, 1, 0])
    # Upstream covered the landlord then led a new trick after two passes.
    assert np.allclose(np.expm1(result[0, 1, [18, 22, 26]]), [1, 0, 1])


def test_evidence_changes_expert_weights_without_oracle_team():
    model = MatchupNet(5).eval()
    with torch.no_grad():
        model.recognizer[-1].weight.zero_()
        model.recognizer[-1].bias[:] = torch.tensor([8., -8., -8.])
    x = torch.zeros(2, 5)
    evidence = torch.zeros(2, 2, 54)
    evidence[1, :, 0] = 1.
    mixed, weights, values = model.predict(x, evidence)
    assert torch.allclose(weights[0], torch.ones(3)/3)
    assert weights[1, 0] > .7 and torch.allclose(weights.sum(1), torch.ones(2))
    assert torch.allclose(mixed[0], values[0].mean(0))
    assert torch.all(mixed[:, 2:4] >= 0)


def test_excess_loss_and_high_stakes_direct_policy_gradient():
    pred = torch.zeros(4, 5, requires_grad=True)
    payout = torch.tensor([[1., 3.], [1., 3.], [-1., -3.], [-3., -1.]])
    loss = objective(pred, payout, torch.zeros(4), torch.tensor([False, True, False, False]))
    loss.sum().backward()
    grad = pred.grad[:, 4]
    assert grad[0] < 0 and grad[1] == 2*grad[0]
    assert grad[2] > -grad[0] and grad[3] == -grad[2]
    assert pred.grad[2, 3] < 0 and pred.grad[0, 3] == 0


def test_search_selection_is_blind_to_returns_and_deduplicates_deals():
    pub = torch.zeros(8, 109)
    pub[:, 35] = 2
    b = dict(public=pub, seed=torch.arange(8), move=torch.ones(8, 19), gap=torch.arange(-4, 4))
    used = set()
    first = select(b, used, 4, 0)
    b['payout'] = torch.randn(8, 2)
    assert first == select(b, set(), 4, 0)
    assert not set(first).intersection(select(b, used, 4, 0))


@pytest.mark.parametrize('issue', ['none', 'weak', 'tail', 'heavy', 'farmers', 'timeout', 'opponent'])
def test_promotion_requires_all_guards(issue, tmp_path):
    stats = {name: dict(change=dict(mean_diff=1.)) for name in TEAMS}
    stats['all'] = dict(change=dict(ci95=[.1, 2.]), incumbent=dict(loss_32=2, worst_decile=-32),
                        candidate=dict(loss_32=2, worst_decile=-32))
    if issue == 'weak':
        stats['all']['change']['ci95'][0] = 0.
    if issue == 'tail':
        stats['all']['candidate']['worst_decile'] -= 1
    if issue == 'heavy':
        stats['all']['candidate']['loss_32'] += 1
    if issue == 'opponent':
        stats[TEAMS[1]]['change']['mean_diff'] = -.1
    result = gate(stats, int(issue == 'farmers'), int(issue == 'timeout'))
    assert result['promote'] == (issue == 'none')
    folder = tmp_path/'round-0001'
    folder.mkdir()
    path = folder/'candidate.pt'
    path.write_bytes(b'candidate')
    candidate = dict(profile='landlord8', model='round-0001/candidate.pt', sha256=digest(path))
    commit(tmp_path, folder, dict(**result, incumbent=current(tmp_path), candidate=candidate))
    winner = current(tmp_path)
    assert winner == json.loads((folder/'summary.json').read_text())['selected']
    assert profile(tmp_path, winner).profile_id == ('landlord8' if issue == 'none' else 'landlord4')
    if issue == 'none':
        path.write_bytes(b'changed')
        with pytest.raises(ValueError, match='Changed champion'):
            profile(tmp_path, winner)


@pytest.mark.parametrize('prefer_pass', [True, False])
def test_live_gate_honors_both_directions_and_isolates_farmers(monkeypatch, tmp_path, prefer_pass):
    env = replay(9223372037032776183, [0, 1, 1, 1, 1, 0, 0, 13, 1, 0, 1, 1, 0,
                                      0, 3, 8, 0, 0, 61, 0, 0, 24, 0, 0, 2])
    v, legal = env.observe(env.landlord), env.legal(env.landlord)
    actor = Model(load_arch_config('small_v1')).export_policy()
    inputs = actor.cfg.trunk_dim + 153
    net = MatchupNet(inputs)
    with torch.no_grad():
        net.head[-1].weight.zero_()
        values = [1., -1., -2., 2., -1.] if prefer_pass else [-1., 1., 2., -2., 1.]
        net.head[-1].bias[:] = torch.tensor(values*3)
    path = tmp_path/'candidate.pt'
    torch.save(dict(schema=SCHEMA, teams=TEAMS, risk=RISK, inputs=inputs,
                    actor_key=actor_key(actor), model=net.state_dict()), path)
    cfg = replace(load_search_profile('landlord8'), batch_worlds=4, max_worlds=10,
                  opening_worlds=14, payoff_model=str(path), uniform_belief=True)
    sp = SearchPolicy(actor, cfg, device='cpu')
    logits = -np.arange(len(legal))
    if prefer_pass:
        logits[1] = 1
    monkeypatch.setattr(sp, '_root_forward', lambda *_: (logits, np.zeros((15, 3))))
    def rollout(view, matrix, worlds, *args, **kw):
        scores = np.zeros((len(worlds), len(matrix)), int)
        if 'early_loss' in kw:
            kw['early_loss'].fill(False)
            kw['counter_bomb'].fill(False)
            scores[:, 1] = 16
        return True, scores
    monkeypatch.setattr(deadline, 'run_rollout_batch', rollout)
    d = sp.analyze(v, legal)
    assert d.switched_from_prior and d.payoff_report.proposal
    assert d.payoff_report.prefer_pass == prefer_pass
    assert (d.action.kind == ActionKind.PASS) == prefer_pass
    monkeypatch.setattr(deadline, 'predict', lambda *a: pytest.fail('wrong seat'))
    for rel in (1, 2):
        pub = v.public.copy()
        pub[15], pub[15+rel] = 0, 1
        assert sp.analyze(replace(v, public=pub), legal).mode == 'policy_only'
    for phase in (Phase.CALL, Phase.ROB, Phase.DOUBLE):
        assert sp.analyze(replace(v, phase=phase), legal).mode == 'bid_policy'
