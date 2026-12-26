"""End-to-end tests for CUDA graph replay and sparse overflow recovery."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from environment import Action, Observation, State
from gfn.objectives import objective
from policy import Policy
from training.paths import CapExceeded, RolloutScores, rescore, rollout
from training.tensor_rollout import TensorRollout, make_runner


@pytest.fixture(params=[
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
def device(request):
    devices = [torch.cuda.current_device()] if request.param == "cuda" else []
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=devices):
        torch.set_num_threads(1)
        torch.manual_seed(45)
        try:
            yield request.param
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("flow", ["shared", "action_pool"])
def test_tensor_paths_replay_and_gradients(device, flow):
    _check_paths_and_gradients(device, compiled=False, flow=flow)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_compiled_graph_replays_with_updated_weights():
    pytest.importorskip("triton")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(45)
        _check_paths_and_gradients("cuda", compiled=True)


def _check_paths_and_gradients(device, compiled, flow="shared"):
    obs = Observation("batch", 13, 1., .012, .01, (.5, 9.5), ((1, 0), (0, 1), (0, 0)))
    model = Policy(8, 1, flow=flow, flow_prior=True, split_scale=1.3)
    for head in (model.event[-1], model.choices, model.breakpoint, model.flow_head[-1]):
        head.reset_parameters()
    model.to(device)
    runner = TensorRollout(model, obs, 12, K=10, S=10, compiled=compiled)

    def sample(n):
        scores = RolloutScores(device, limit=0)
        clocks = []
        paths = rollout(model, [obs]*n, np.random.default_rng(17), scores=scores, runner=runner,
                        clock_rates=clocks)
        assert scores.trace is not None and runner.menu_rows == sum(p.size for p in paths)
        for path, rates in zip(paths, clocks, strict=True):
            state = State.initial(obs)
            for a, rate in zip(path.actions, rates, strict=True):
                assert rate == pytest.approx(state.rate, rel=1e-14)
                state = state.step(a)
            sampled = path.timed_from_rates(np.random.default_rng(8), rates)
            reference = path.timed(np.random.default_rng(8))
            assert [e['dt'] for e in sampled] == pytest.approx([e['dt'] for e in reference], rel=1e-14)
        return paths, scores

    torch.manual_seed(33)
    original, _ = sample(12)
    torch.manual_seed(33)
    repeat, _ = sample(12)
    assert repeat == original
    # Crossing the state budget must change only how we compute gradients.
    depth = runner.trace_depth
    runner.trace_depth = 0
    torch.manual_seed(33)
    dropped = RolloutScores(device, limit=0)
    assert runner.draw(12, np.random.default_rng(17), 10000, dropped) == original
    assert dropped.trace is None
    runner.trace_depth = depth
    # Reuse the same graph with two unused rows and an updated policy.
    with torch.no_grad():
        model.event[-1].bias[2].add_(.5)
    fresh, scores = sample(10)
    batch = fresh + [original[0], fresh[2]]
    if device == "cuda":
        runner.activation_limit = 0  # Exercise recomputation in backward.

    def evaluate(cache):
        q, k, v, mask, groups, _ = rescore(model, batch, chunk=13, scores=cache)
        loss = objective(q, k, v, mask, "SubTB", .99)
        gradients = torch.autograd.grad(loss, tuple(model.parameters()))
        return (q, k, v, mask, groups, loss, *gradients)

    fast = evaluate(scores)
    assert runner.replay is not None
    reference = evaluate(None)
    for a, b in zip(fast, reference):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
    for q, k, p in zip(reference[0], reference[1], fresh):
        assert q.sum().item() == pytest.approx(p.log_behavior, abs=1.e-5)
        assert k.sum().item() == pytest.approx(p.log_reward, abs=1.e-10)
    with pytest.raises(ValueError):
        rescore(model, [replace(fresh[0], log_reward=0.)]+batch[1:], scores=scores)


@torch.no_grad()
def test_replay_checks_physical_jumps_and_resets_buffers(device):
    obs = Observation("saved", 20, 1., .01, .002, (5.,), ((1,), (0,)))
    model = Policy(8, 1).to(device)
    runner = TensorRollout(model, obs, 4, K=4, S=4)
    scores = RolloutScores(device, limit=0)
    fresh = runner.draw(1, np.random.default_rng(22), 200, scores)
    assert scores.trace is not None
    actions = (Action("M", 0), Action("R", 0, 13), Action("C", 1, 2), Action("C", 0, 1))
    state = State.initial(obs)
    reward = 0.
    for a in actions:
        reward += state.log_weight(a)
        state = state.step(a)
    saved = replace(fresh[0], actions=actions, log_reward=reward, log_behavior=-99.)
    for invalid in (actions[:-1], actions+(Action("R", 0, 12),),
                    (actions[0], Action("R", 0, 20), *actions[2:]),
                    (actions[0], Action("R", 0, 1 << 70), *actions[2:]),
                    (*actions[:2], Action("C", 2, 1), actions[3]),
                    (Action("M", 1), *actions[1:])):
        with pytest.raises(ValueError):
            rescore(model, fresh+[replace(saved, actions=invalid)], scores=scores)
    with pytest.raises(ValueError):
        rescore(model, fresh+[replace(saved, log_reward=0.)], scores=scores)
    # Check reuse after a failed replay and after changing the replay batch.
    for tail in ([saved], [saved, saved, fresh[0]], [saved]):
        assert runner.replay_trace(tail) is not None
        fast = rescore(model, fresh+tail, scores=scores)
        reference = rescore(model, fresh+tail)
        for x, y in zip(fast[:5], reference[:5]):
            torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-6)


def test_overflow_resumes_from_the_selected_jump(device):
    obs = Observation("small", 8, 1., 0., .02, (), ((), ()))
    model = Policy(8, 1).to(device)
    runner = TensorRollout(model, obs, 32, K=2, S=1)
    scores = RolloutScores(device, limit=0)
    clocks = []
    paths = rollout(model, [obs]*32, np.random.default_rng(1), runner=runner, scores=scores,
                    clock_rates=clocks)
    assert not clocks
    assert runner.state.overflow.any() and scores.trace is None
    for p, overflow in zip(paths, runner.state.overflow.tolist()):
        assert (p.actions[0].kind == "R") == overflow
        s = State.initial(obs)
        for a in p.actions:
            s = s.step(a)
        assert s.terminal
    with torch.no_grad():
        q, k, *_ = rescore(model, paths)
    for i, p in enumerate(paths):
        assert q[i].sum().item() == pytest.approx(p.log_behavior, abs=1.e-6)
        assert k[i].sum().item() == pytest.approx(p.log_reward, abs=1.e-10)


@torch.no_grad()
def test_growth_retains_frozen_jumps_and_compacts_traces(device, monkeypatch):
    obs = Observation("growth", 8, 1., 0., .02, (), ((), ()))
    model = Policy(8, 1)
    for head in (model.event[-1], model.choices, model.breakpoint, model.flow_head[-1]):
        head.reset_parameters()
    model.to(device)
    runner = TensorRollout(model, obs, 4, K=4, S=1, grow=True)
    split = Action("R", 0, 2)
    again = Action("R", 2, 5)
    prefixes = [(split, again, Action("C", 1, 3)),  # Gapped join exceeds S at depth 3.
                (split, Action("C", 0, 1)),         # Two adjacent masks at depth 2.
                (split, again, Action("R", 1, 1)),  # Fifth lineage exceeds K.
                (Action("C", 0, 1),)]               # Already terminal at growth.

    # Choose the narrow graph's Gumbel winners without changing log probabilities.
    # All bins are single links. Before freezing, each split increments counts.
    p = runner.P
    winners = torch.tensor([[p+1, p+18, 4], [p+1, 0, 0], [p+1, p+18, p+8], [0, 0, 0]],
                           device=device)
    advance = runner._advance

    def force_prefix():
        col = winners[runner.rows, (runner.state.counts-2).clamp_min(0)]
        runner.noise.zero_().scatter_(1, col[:, None], -1000.)
        return advance()

    monkeypatch.setattr(runner, "_advance", force_prefix)
    for batch in (4, 3):
        torch.manual_seed(51)
        scores = RolloutScores(device, limit=0)
        paths = runner.draw(batch, np.random.default_rng(12), 200, scores)
        assert len(paths) == batch
        assert runner.wide is not None and scores.trace.runner is runner.wide
        assert runner.state.overflow.tolist() == [True, True, True, False]
        assert runner.menu_rows == sum(path.size for path in paths)
        for path, prefix in zip(paths, prefixes):
            assert path.actions[:len(prefix)] == prefix
            state = State.initial(obs)
            for action in path.actions:
                state = state.step(action)
            assert state.terminal
        fast = rescore(model, paths, scores=scores, chunk=7)
        sparse = rescore(model, paths, chunk=7)
        for got, expected in zip(fast[:4], sparse[:4]):
            torch.testing.assert_close(got, expected, rtol=2e-5, atol=2e-6)
        for row, path in enumerate(paths):
            assert fast[0][row].sum().item() == pytest.approx(path.log_behavior, abs=1.e-5)
            assert fast[1][row].sum().item() == pytest.approx(path.log_reward, abs=1.e-10)
        # The inference path omits pre-action states and reuses both graphs.
        torch.manual_seed(51)
        clocks = []
        assert runner.draw(batch, np.random.default_rng(12), 200, clock_rates=clocks) == paths
        for path, rates in zip(paths, clocks, strict=True):
            assert path.timed_from_rates(np.random.default_rng(8), rates) == path.timed(np.random.default_rng(8))

    # Three splits leave five unresolved lineages. The frozen fourth tick
    # must not consume one of this path's five allowed decisions.
    runner.window = 4
    with pytest.raises(CapExceeded) as error:
        runner.draw(4, np.random.default_rng(12), 5)
    assert 2 in error.value.details["active"]
    assert len(error.value.details["actions"][2]) == 5


def test_tensor_cap_and_selection(device):
    obs = Observation("cap", 10, 1., .02, .01, (1.,), ((1,), (0,), (0,)))
    model = Policy(8, 1).to(device)
    assert make_runner(model, [obs], 128, "sparse") is None
    assert make_runner(model, [obs, replace(obs, name="other")], 128) is None
    assert make_runner(model, [obs], 128, explore=2) is None
    if device == "cuda":
        with pytest.raises(ValueError, match="one observation"):
            make_runner(model, [obs], 128, "tensor", explore=2)
    runner = TensorRollout(model, obs, 5, K=3, S=1)
    with pytest.raises(CapExceeded) as error:
        rollout(model, [obs]*5, np.random.default_rng(1), cap=1, runner=runner)
    assert error.value.details["active"] == list(range(5))
    assert all(len(actions) == 1 for actions in error.value.details["actions"])
