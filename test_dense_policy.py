"""Fixed-slot scoring must match the sparse reference, including gradients."""
from itertools import combinations

import pytest
import torch

from environment import Action, Observation, State
from environment.batched import BatchedState
from policy import Policy
from policy.batched import FeatureBuilder
from policy.dense import DensePolicy, breakpoint_bounds


def _states(sites):
    if not sites:
        obs = Observation("plain", 1, 1., 0., 0., (), ((), ()))
        start = State.initial(obs)
        return [start, start.step(Action("C", 0, 1))]
    obs = Observation("sites", 14, 1., .01, .02, (.5, 10.25, 12.5),
                      ((1, 0, 1), (0, 1, 0), (0, 0, 0)))
    start = State.initial(obs)
    split = start.step(Action("R", 0, 1))
    gapped = split.step(Action("R", 3, 5)).step(Action("C", 2, 4))
    resolved = start.step(Action("M", 0)).step(Action("M", 1)).step(Action("M", 2))
    terminal = resolved.step(Action("C", 0, 1)).step(Action("C", 0, 1))
    return [start, split, gapped, resolved, terminal]


def _support(states, K):
    pairs = dict(zip(combinations(range(K), 2), range(K*(K-1)//2)))
    mask = torch.zeros(len(states), len(pairs)+8*K+states[0].obs.m, dtype=torch.bool)
    for row, s in enumerate(states):
        for a in s.coalescences:
            mask[row, pairs[a.i, a.j]] = True
        for i, count in s.splits:
            off = len(pairs)+i*8
            mask[row, off:off+count] = True
        for site in s.eligible:
            mask[row, len(pairs)+8*K+site] = True
    return mask


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
@pytest.mark.parametrize("sites,flow", [
    (True, "shared"), (True, "detached"), (True, "source"), (True, "separate"),
    (False, "shared"), (True, "action_pool"), (False, "action_pool"),
])
def test_dense_matches_sparse(device, sites, flow):
    K, S = 6, 4
    states = _states(sites)
    obs = states[0].obs
    state = BatchedState.from_states(states, device, K, S)
    mode = "unit" if flow == "shared" else "physical"
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(34)
        model = Policy(8, 1, flow=flow, flow_prior=True, mutation_base=mode, split_scale=1.75)
        for head in (model.choices, model.breakpoint, model.event[-1], model.flow_head[-1]):
            head.reset_parameters()
    model.to(device)
    dense = DensePolicy(model, obs, device, K)
    f = FeatureBuilder(obs, device, K)(state)
    lp, values = dense(f)
    with torch.no_grad():
        sampled, unused = dense(f, need_value=False)
    assert unused is None
    torch.testing.assert_close(sampled, lp)
    sparse, target = model(states[:-1])
    keep = _support(states, K).to(device)
    assert torch.isneginf(lp[~keep]).all() and values[-1] == 0.
    expected = sparse[torch.isfinite(sparse)]
    torch.testing.assert_close(lp[keep], expected, rtol=2e-6, atol=1e-6)
    torch.testing.assert_close(values[:-1], target, rtol=2e-6, atol=1e-6)

    def gradients(scores, flow_values):
        loss = scores.square().mean() + flow_values.sum()
        return torch.autograd.grad(loss, tuple(model.parameters()))

    got = gradients(lp[keep], values)
    want = gradients(expected, target)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


@torch.no_grad()
def test_action_pools_average_legal_jumps():
    states = _states(True)
    obs, K, width = states[0].obs, 6, 8
    f = FeatureBuilder(obs, "cpu", K)(BatchedState.from_states(states, "cpu", K, 4))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(34)
        model = Policy(width, 1, flow="action_pool")
    embeddings, inputs = [], []
    model.action.register_forward_hook(lambda m, args, out: embeddings.append(out))
    model.flow_head.register_forward_pre_hook(lambda m, args: inputs.append(args[0]))
    DensePolicy(model, obs, "cpu", K)(f)
    actions, = embeddings
    flow_input, = inputs

    # Enumerate exact jumps from the public menu. Each link in a breakpoint
    # bin contributes one copy of its splitting lineage's embedding.
    pairs = list(combinations(range(K), 2))
    expected = actions.new_zeros(len(states), 3, 2*width)
    for row, state in enumerate(states):
        coal = [pairs.index((a.i, a.j)) for a in state.coalescences]
        split = [len(pairs)+a.i for a in state.menu if a.kind == "R" for _ in range(a.size)]
        mut = [len(pairs)+K+site for site in state.eligible]
        for kind, slots in enumerate((coal, split, mut)):
            if slots:
                expected[row, kind] = actions[row, slots].mean(0)
    torch.testing.assert_close(flow_input[:, width+f.globals.shape[1]:], expected.flatten(1))


def test_action_pool_flow_gradients_reach_shared_embeddings():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(34)
        model = Policy(8, 1, flow="action_pool")
        model.flow_head[-1].reset_parameters()  # The initial zero head blocks upstream gradients.
    _, values = model(_states(True)[:-1])
    values.sum().backward()
    for layer in (model.encoder.summary[0], model.action[0], model.flow_head[0]):
        assert layer.weight.grad.norm() > 0
    for head in (model.event, model.choices, model.breakpoint):
        assert all(p.grad is None for p in head.parameters())


def test_partition_endpoints():
    lengths = [0, 1, 7, 8, 13, 2**61+3]
    start, stop = breakpoint_bounds(torch.tensor(lengths)[:, None], torch.arange(-1, 9))
    for i, links in enumerate(lengths):
        n = min(links, 8)
        assert start[i, 1:n+1].tolist() == [j*links//n for j in range(n)]
        assert stop[i, 1:n+1].tolist() == [(j+1)*links//n for j in range(n)]
        assert (stop[i, n+1:] == start[i, n+1:]).all()
        assert stop[i, 0] == start[i, 0] == 0
