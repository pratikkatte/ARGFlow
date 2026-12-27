"""Compare conditional KL on saved tensor states against physical sparse replay."""
from pathlib import Path

import numpy as np
import pytest
import torch

from environment import Action, Observation, State
from gfn.conditional import conditional_loss
from likelihood.history import Episode
from policy import Policy
from training.paths import rescore
from training.tensor_rollout import TensorRollout


@pytest.fixture(params=[
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
def device(request):
    devices = [torch.cuda.current_device()] if request.param == "cuda" else []
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=devices):
        torch.set_num_threads(1)
        torch.manual_seed(718)
        try:
            yield request.param
        finally:
            torch.set_num_threads(threads)


def episode(obs, *actions):
    state = State.initial(obs)
    reward = 0.
    for action in actions:
        reward += state.log_weight(action)
        state = state.step(action)
    assert state.terminal
    # Replay scores must come from the current policy.
    return Episode(obs, actions, reward, -12345.)


def policy(device, snp):
    model = Policy(8, 1, snp_bins=snp, split_scale=.25, flow_prior=True)
    for head in (model.event[-1], model.choices, model.breakpoint, model.flow_head[-1]):
        head.reset_parameters()
    return model.to(device)


def compare(model, paths, fresh, pairs, monkeypatch, *, require_dense):
    def evaluate(q, k, saved):
        loss, n = conditional_loss(model, paths, q, k, pairs=pairs, chunk=3,
                                   rng=np.random.default_rng(33), traces=saved)
        grads = torch.autograd.grad(loss, (q, *model.parameters()), allow_unused=True)
        return n, (loss, *grads)

    q, k, *_ = rescore(model, paths)
    count, reference = evaluate(q, k, ())
    if require_dense:
        def unexpected_sparse_call(states):
            pytest.fail("A supported trace was sent through the sparse policy")
        monkeypatch.setattr(model, "forward", unexpected_sparse_call)
    traces = []
    q, k, *_ = fresh.rescore(paths, chunk=7, traces=traces)
    assert traces[0] is fresh
    if require_dense:
        assert sum(len(t.paths) for t in traces) == len(paths)
    else:
        assert len(traces) == 1
    n, actual = evaluate(q, k, traces)
    assert count == n > 0
    for got, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(got, expected, rtol=3.e-5, atol=2.e-6)
    return n


@pytest.mark.parametrize("snp,pairs,tail", [
    (True, 8, True), (False, 8, True), (True, 3, False),
])
def test_conditional_trace_scores_and_gradients(device, snp, pairs, tail, monkeypatch):
    obs = Observation("links", 31, 1., .05, .025, (10.2, 25.4),
                      ((1, 0), (0, 1), (0, 0), (0, 0)))
    m0, m1, c = Action("M", 0), Action("M", 1), Action("C", 0, 1)
    # Together these have all nine event-kind pairs. Some swaps would involve
    # a newly created lineage or move a merger ahead of a required mutation.
    paths = [
        episode(obs, Action("R", 1, 12), Action("C", 1, 2), m0, m1, Action("C", 0, 3), c, c),
        episode(obs, m0, Action("C", 0, 2), m1, c, c),
        episode(obs, Action("C", 2, 3), Action("R", 1, 28), m1, m0, c, c, c),
        episode(obs, m1, Action("R", 2, 14), Action("R", 1, 25), m0, c, c, c, c, c),
    ]
    model = policy(device, snp)
    runner = TensorRollout(model, obs, 4, K=5, S=4, compact_traces=True,
                           grow=True, wide_shape=(7, 6))
    # The last path is longer and needs a wider graph than the first three.
    fresh = runner.replay_trace(paths[:3])
    if not snp:
        # A freeze before expansion can put visits out of trajectory-depth order.
        # Exercise a nonmonotone mapping for both jumps of each pair.
        fresh.indices = fresh.indices.flip(0)
        fresh.actions = fresh.actions.flip(0)
        fresh.fields = [x.flip(0) for x in fresh.fields]
    if not tail:
        monkeypatch.setattr(runner, "replay_trace", lambda paths: None)
    if device == "cuda" and not snp:
        runner.activation_limit = 0  # Exercise recomputation during backward.
    count = compare(model, paths, fresh, pairs, monkeypatch, require_dense=tail)
    if pairs == 8:
        assert count == 16


def test_swap_can_exceed_original_trace_capacity(device, monkeypatch):
    obs = Observation("full", 31, 1., 0., .025, (), ((),) * 4)
    c = Action("C", 0, 1)
    # C then R fits four rows. R then C needs a fifth row for the intermediate
    # state. Both this swap and the later disjoint C/C swap must contribute.
    paths = [episode(obs, c, Action("R", 0, 9), Action("C", 2, 3), c, c)]
    model = policy(device, True)
    runner = TensorRollout(model, obs, 1, K=4, S=2, compact_traces=True)
    trace = runner.replay_trace(paths)
    assert compare(model, paths, trace, 8, monkeypatch, require_dense=False) == 2


def test_swap_cannot_move_an_event_past_termination(device, monkeypatch):
    obs = Observation("terminal", 3, 1., 0., .025, (), ((),) * 2)
    # The last C would finish ancestry if moved before the final R on
    # already-complete material. Only the initial R/R swap is legal.
    paths = [episode(obs, Action("R", 0, 2), Action("R", 0, 2), Action("C", 0, 2),
                     Action("R", 2, 1), Action("C", 0, 1))]
    model = policy(device, False)
    runner = TensorRollout(model, obs, 1, K=4, S=1)
    trace = runner.replay_trace(paths)
    assert compare(model, paths, trace, 8, monkeypatch, require_dense=True) == 1


def test_trace_without_valid_swaps(device):
    # The first merger makes the mutation eligible. The mutation in turn
    # removes the constraint on the last merger.
    obs = Observation("required", 10, 1., .01, .01, (5.,), ((1,), (1,), (0,)))
    c = Action("C", 0, 1)
    paths = [episode(obs, c, Action("M", 0), c)]
    model = policy(device, True)
    trace = TensorRollout(model, obs, 1, K=3, S=1).replay_trace(paths)
    q, k, *_ = trace.rescore(paths, chunk=2)
    loss, count = conditional_loss(model, paths, q, k, pairs=8, chunk=1,
                                   rng=np.random.default_rng(33), traces=[trace])
    assert loss.device == q.device and loss.item() == count == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_training_reuses_fresh_and_replay_traces(tmp_path, monkeypatch):
    from configuration import load_config, training_settings
    from gfn import conditional
    from training.engine import train

    root = Path(__file__).resolve().parent
    cfg = load_config(root / "configs/s4-adaptive-ess-5k.yaml")
    settings = training_settings(17, device="cuda", config=cfg, out=tmp_path/"fit")
    settings.update(data=str(root/settings["data"]), rollout_backend="tensor", compact_traces=True,
                    snp_bins=True, steps=2, width=8, depth=1, batch=8, replay=2, capacity=8, ess_gamma=.5,
                    replay_top_fraction=.5, log_every=1)
    traced = []
    original = conditional.conditional_loss

    def checked(*args, **kwargs):
        traced.append([len(trace.paths) for trace in kwargs["traces"]])
        return original(*args, **kwargs)

    monkeypatch.setattr(conditional, "conditional_loss", checked)
    threads = torch.get_num_threads()
    try:
        train(settings, stop=1)
        _, history = train({}, resume=tmp_path/"fit/latest.pt")
    finally:
        torch.set_num_threads(threads)
    assert traced == [[8], [6, 2]]
    assert history[-1]["replayed"] == 2
    for row in history:
        assert row["conditional_pairs"] > 0
        assert 0 < row["ess_beta"] <= 1
        assert row["ess_tempered"] >= .5 * row["fresh"]
        assert row["loss"] == pytest.approx(row["subtb_loss"] + 10*row["conditional_kl"] + row["ess_loss"])
