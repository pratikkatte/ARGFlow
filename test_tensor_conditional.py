"""Conditional gradient parity on fresh, replay and overflowed tensor snapshots."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from environment import Action, Observation, State
from gfn import conditional
from likelihood.history import Episode
from policy import Policy
from training.paths import RolloutScores, rescore
from training.tensor_rollout import TensorRollout


@pytest.fixture(autouse=True)
def small_torch():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(386)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


def model_for(device, snp):
    model = Policy(8, 1, snp_bins=snp, split_scale=.25, flow_prior=True)
    for head in (model.event[-1], model.breakpoint, model.choices):
        head.reset_parameters()
    return model.to(device)


def panel():
    return Observation('conditional', 31, 1., .05, .004, (4.6, 10.2, 25.4),
                       ((1, 1, 0), (0, 0, 1), (0, 0, 0), (0, 0, 0)))


def evaluate(model, paths, scores, trace, *, pairs=8):
    traces = []
    if trace is None:
        q, k, *_ = rescore(model, paths, chunk=37, scores=scores)
    else:
        q, k, *_ = trace.rescore(paths, chunk=37, traces=traces)
        scores.saved_traces = traces
    rng = np.random.default_rng(291)
    value, count = conditional.conditional_loss(model, paths, q, k, pairs=pairs, chunk=17,
                                                rng=rng, traces=traces)
    assert count > 0
    grad = torch.autograd.grad(value, tuple(model.parameters()), allow_unused=True)
    return value.detach(), count, grad, rng.random()


def assert_match(reference, actual):
    loss, count, grads, state = reference
    observed, n, measured, after = actual
    assert n == count and state == after
    torch.testing.assert_close(observed, loss, atol=1e-6, rtol=2e-5)
    for x, y in zip(measured, grads, strict=True):
        torch.testing.assert_close(x, y, atol=3e-6, rtol=5e-5)


@pytest.mark.parametrize('snp', [True, False])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA hardware required'))])
def test_reuses_fresh_and_replay_traces(snp, device, monkeypatch):
    model = model_for(device, snp)
    runner = TensorRollout(model, panel(), 9, K=16, S=12, compact_traces=True, activation_checkpoint_mib=0)
    scores = RolloutScores(device, limit=0)
    fresh = runner.draw(7, np.random.default_rng(87), 512, scores)
    assert scores.trace is not None
    paths = fresh + [replace(p, log_behavior=-1000.) for p in fresh[:2]]
    reference = evaluate(model, paths, None, None)

    def no_sparse(*args):
        pytest.fail('unexpected sparse reconstruction')

    monkeypatch.setattr(conditional, '_sparse_losses', no_sparse)
    actual = evaluate(model, paths, scores, scores.trace)
    assert len(scores.saved_traces) == 2
    assert_match(reference, actual)


def test_reuses_expanded_trace_with_sparse_replay(monkeypatch):
    model = model_for('cpu', True)
    runner = TensorRollout(model, panel(), 9, K=4, S=1, grow=True, compact_traces=True)
    advance = runner._advance

    def split_at_capacity():
        # The narrow trace freezes before the next polling window. The next
        # action's snapshot must be gathered from the expanded trace.
        runner.noise.zero_()
        runner.noise[:, runner.P] = -1000.
        return advance()

    monkeypatch.setattr(runner, '_advance', split_at_capacity)
    scores = RolloutScores('cpu', limit=0)
    fresh = runner.draw(7, np.random.default_rng(87), 512, scores)
    assert scores.trace is not None and scores.trace.runner is runner.wide
    # A different observation cannot be packed in this runner's replay.
    paths = fresh + [replace(p, obs=replace(p.obs, name='other')) for p in fresh[:2]]
    reference = evaluate(model, paths, None, None)
    actual = evaluate(model, paths, scores, scores.trace)
    assert len(scores.saved_traces) == 1
    assert_match(reference, actual)


def episode(obs, actions):
    state = State.initial(obs)
    k = 0.
    for a in actions:
        k += state.log_weight(a)
        state = state.step(a)
    assert state.terminal
    return Episode(obs, tuple(actions), k, 0.)


def test_swap_overflow_falls_back_without_resampling(monkeypatch):
    # The observed merge frees a slot for the split. Swapping the events
    # would exceed the tensor lineage limit, even though it is a legal path.
    obs = Observation('overflow', 31, 1., 0., .004, (), ((),)*4)
    model = model_for('cpu', True)
    runner = TensorRollout(model, obs, 1, K=4)
    p = episode(obs, [Action('C', 0, 1), Action('R', 0, 10), Action('C', 2, 3),
                      Action('C', 0, 1), Action('C', 0, 1)])
    scores = RolloutScores('cpu', limit=0)
    scores.trace = runner.replay_trace([p])
    reference = evaluate(model, [p], None, None)
    hits = []
    sparse = conditional._sparse_losses

    def checked(*args):
        hits.append(1)
        return sparse(*args)

    monkeypatch.setattr(conditional, '_sparse_losses', checked)
    actual = evaluate(model, [p], scores, scores.trace)
    assert hits == [1]
    assert_match(reference, actual)


@pytest.mark.parametrize('snp', [True, False])
def test_terminal_merge_cannot_move_ahead_of_split(snp):
    # The third row is already resolved when split. Moving the last merge
    # before that split would end the trajectory, leaving no valid split.
    model = model_for('cpu', snp)
    obs = Observation('terminal', 31, 1., 0., .004, (), ((),)*2)
    p = episode(obs, [Action('R', 0, 12), Action('R', 0, 12), Action('C', 0, 2),
                      Action('R', 2, 4), Action('C', 0, 1)])
    runner = TensorRollout(model, obs, 1)
    scores = RolloutScores('cpu', limit=0)
    scores.trace = runner.replay_trace([p])
    assert scores.trace is not None
    reference = evaluate(model, [p], None, None)
    actual = evaluate(model, [p], scores, scores.trace)
    assert_match(reference, actual)


def test_ineligible_mutation_and_blocked_merge_are_ignored():
    model = model_for('cpu', True)
    obs = Observation('blocked', 31, 1., .05, .004, (5.1,), ((1,), (1,), (0,)))
    # The first merge makes mutation 0 eligible. It must occur before the
    # terminal merge, so neither pair may be reversed.
    p = episode(obs, [Action('C', 0, 1), Action('M', 0), Action('C', 0, 1)])
    runner = TensorRollout(model, obs, 1)
    trace = runner.replay_trace([p])
    traces = [trace]
    q, k, *_ = trace.rescore([p], chunk=5)
    loss, count = conditional.conditional_loss(model, [p], q, k, pairs=8, chunk=5,
                                               rng=np.random.default_rng(23), traces=traces)
    assert count == loss.item() == 0
