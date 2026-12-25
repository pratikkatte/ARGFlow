"""End-to-end tests for CUDA graph replay and sparse overflow recovery."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from environment import Observation, State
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


def test_tensor_paths_replay_and_gradients(device):
    obs = Observation("batch", 13, 1., .012, .01, (.5, 9.5), ((1, 0), (0, 1), (0, 0)))
    model = Policy(8, 1, flow_prior=True, split_scale=1.3)
    for head in (model.event[-1], model.choices, model.breakpoint, model.flow_head[-1]):
        head.reset_parameters()
    model.to(device)
    runner = TensorRollout(model, obs, 12, K=10, S=10)

    def sample(n):
        scores = RolloutScores(device, limit=0)
        paths = rollout(model, [obs]*n, np.random.default_rng(17), scores=scores, runner=runner)
        assert scores.trace is not None and runner.menu_rows == sum(p.size for p in paths)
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

    fast, reference = evaluate(scores), evaluate(None)
    for a, b in zip(fast, reference):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
    for q, k, p in zip(reference[0], reference[1], fresh):
        assert q.sum().item() == pytest.approx(p.log_behavior, abs=1.e-5)
        assert k.sum().item() == pytest.approx(p.log_reward, abs=1.e-10)
    with pytest.raises(ValueError):
        rescore(model, [replace(fresh[0], log_reward=0.)]+batch[1:], scores=scores)


def test_overflow_resumes_from_the_selected_jump(device):
    obs = Observation("small", 8, 1., 0., .02, (), ((), ()))
    model = Policy(8, 1).to(device)
    runner = TensorRollout(model, obs, 32, K=2, S=1)
    scores = RolloutScores(device, limit=0)
    paths = rollout(model, [obs]*32, np.random.default_rng(1), runner=runner, scores=scores)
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
