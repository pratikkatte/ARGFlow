"""Verify exact link probabilities, sparse/dense parity and S6 support."""
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch

from checks import validate_batch
from environment import Action, Observation, State, read_data
from environment.batched import BatchedState
from policy import Policy
from policy.batched import FeatureBuilder
from policy.dense import DensePolicy
from policy.snp import conflicts
from training.metrics import policy_summary
from training.paths import RolloutScores, rescore, rollout
from training.tensor_rollout import TensorRollout

ROOT = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def fixed_seed():
    old = torch.get_num_threads()
    with torch.random.fork_rng():
        torch.set_num_threads(1)
        torch.manual_seed(31)
        yield
    torch.set_num_threads(old)


def crossing():
    # Includes identical carrier sets in one base, an integer site and two tails.
    return Observation("cross", 19, 1., .03, .012, (2., 2.9, 5., 14.5),
                       ((1,1,1,0), (1,1,0,1), (0,0,1,0), (0,0,0,0)))


def exact_law(s, model):
    lp = model([s])[0][0]
    law = {}
    for col, a in enumerate(s.menu):
        assert a == s.action_at(col)
        for j in range(a.j, a.j+a.size):
            link = Action(a.kind, a.i, j)
            assert s.selection(link) == (col, a.size)
            assert link not in law
            law[link] = float(lp[col].detach().exp())/a.size
    assert min(law.values()) > 0 and sum(law.values()) == pytest.approx(1., abs=1e-12)
    return law


def test_support_across_gaps_and_changed_lineage_bounds():
    obs = crossing()
    assert obs.snp_edges == (1,3,6,15,19)
    legacy = Policy(8, 1)
    snp = Policy(8, 1, snp_bins=True, snp_mix=0.)
    guided = Policy(8, 1, snp_bins=True)
    old = State.initial(obs)
    for action in [None, Action('R', 0, 4), Action('R', 4, 11), Action('C', 3, 5),
                   Action('M', 3)]:
        if action:
            old = old.step(action)
        current = replace(old, snp_bins=True)
        p = exact_law(old, legacy)
        assert exact_law(current, snp) == pytest.approx(p, abs=1e-12)
        q = exact_law(current, guided)
        assert p.keys() == q.keys()
        assert current.rate == old.rate
        for a in q:
            assert current.log_weight(a) == old.log_weight(a)
            if a.kind != 'R':
                assert p[a] == pytest.approx(q[a], abs=1e-12)
        for i, mat in enumerate(current.material):
            links = [a for a in q if a.kind == 'R' and a.i == i]
            assert len(links) == mat.links
            assert sum(q[a] for a in links) == pytest.approx(sum(p[a] for a in links))


def test_s6_conflicts_and_guidance():
    obs, = read_data(ROOT/'data/S6/test.jsonl')
    edges = obs.snp_edges
    for lo, hi, (i,j,span) in zip(edges, edges[1:], conflicts(obs)):
        candidates = [int(obs.positions[b])-int(obs.positions[a])
                      for a,b in combinations(range(obs.m),2)
                      if int(obs.positions[a]) < lo and int(obs.positions[b]) >= hi-1
                      and obs.targets[a] & obs.targets[b]
                      and obs.targets[a] & ~obs.targets[b]
                      and obs.targets[b] & ~obs.targets[a]]
        assert span == min(candidates,default=0)
    s = State.initial(obs, True)
    model = Policy(snp_bins=True)
    lp = model([s])[0][0]
    assert torch.isfinite(lp).all()
    assert float(lp.detach().exp().sum()) == pytest.approx(1.)
    col, width = s.selection(Action('R', 0, 12279))
    assert width == 63 and s.menu[col].stop == 12342
    assert s.selection(Action('R', 0, 12341)) == (col, width)
    assert s.selection(Action('R', 0, 12342))[0] == col+1
    p = lp.exp().detach()
    assert p[col]/sum(p[k] for k,a in enumerate(s.menu) if a.kind=='R' and a.i==0) > .1
    with pytest.raises(ValueError):
        Policy(snp_bins=True, snp_mix=1.)


@torch.no_grad()
def test_s6_tensor_histories_against_independent_clocks_and_sparse_policy():
    obs, = read_data(ROOT/'data/S6/test.jsonl')
    model = Policy(snp_bins=True, snp_mix=.5, split_scale=.25)
    runner = TensorRollout(model, obs, 2, K=14, S=16, grow=True)
    paths = runner.draw(2, np.random.default_rng(781), 10000)
    rng = np.random.default_rng(782)
    audit = validate_batch(model, paths, [p.timed(rng) for p in paths])
    assert audit['checked'] == 2
    assert audit['max_target_error'] < 1e-7
    assert audit['max_logq_error'] < 1e-6


@pytest.mark.parametrize('obs', [
    crossing(), Observation('none', 8, 1., 0., .01, (), ((), ())),
    Observation('unit', 1, 1., 0., .01, (), ((), ())),
    read_data(ROOT/'data/S6/test.jsonl')[0]
], ids=['cross','empty','no-links','s6'])
def test_dense_sparse_scores_and_gradients(obs):
    states = [State.initial(obs, True)]
    if obs.length > 4:
        states.append(states[0].step(Action('R',0,4)))
        states.append(states[-1].step(Action('R',obs.n,obs.length-1)))
        states.append(states[-1].step(Action('C',obs.n-1,obs.n+1)))
    model = Policy(8, 1, snp_bins=True, snp_mix=.37, flow='action_pool')
    for head in [model.breakpoint, model.choices, model.event[-1], model.flow_head[-1]]:
        head.reset_parameters()
    sparse, values = model(states)
    K = obs.n+3
    f = FeatureBuilder(obs, 'cpu', K)(BatchedState.from_states(states,'cpu',K,5))
    dense, v = DensePolicy(model,obs,'cpu',K)(f)
    assert not dense.isnan().any()
    for row, s in enumerate(states):
        torch.testing.assert_close(dense[row][dense[row].isfinite()], sparse[row, :s.menu_size],
                                   atol=1e-6, rtol=2e-6)
    torch.testing.assert_close(values, v)
    def grad(q,value):
        loss = q[q.isfinite()].square().mean()+value.sum()
        return torch.autograd.grad(loss, tuple(model.parameters()))
    for a,b in zip(grad(sparse, values),grad(dense,v)):
        torch.testing.assert_close(a,b,rtol=3e-5,atol=4e-6)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda',marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA hardware required'))])
def test_snp_rollout_and_replay(device):
    obs = crossing()
    model = Policy(8, 1, snp_bins=True, snp_mix=.63).to(device)
    model.breakpoint.reset_parameters()
    runner = TensorRollout(model,obs,8,K=14,S=16,grow=True,compiled=device=='cuda')
    scores = RolloutScores(device, limit=0)
    paths = runner.draw(8,np.random.default_rng(37),10000,scores)
    assert scores.trace is not None
    stats = policy_summary(paths)
    assert stats['mean_decisions'] == np.mean([p.size for p in paths])
    assert stats['longest'] == max(p.size for p in paths)
    legacy = rollout(Policy(8,1), [obs]*2, np.random.default_rng(43))
    batch = paths+legacy
    fast = rescore(model,batch,chunk=37,scores=scores)
    slow = rescore(model,batch,chunk=37)
    for a,b in zip(fast[:5],slow[:5]):
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6)
    for p,q in zip(paths,fast[0]):
        assert q.sum().item() == pytest.approx(p.log_behavior,abs=1e-5)
    fast[0].sum().backward()
    g = model.breakpoint.weight.grad
    assert torch.isfinite(g).all() and g.norm() > 0
