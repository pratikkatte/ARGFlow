"""SNP rollout and replay checks for bounded, lossless GPU state snapshots."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from configuration import configure, load_config, normalize_checkpoint, wide_shape
from environment import Action, Observation, read_data
from gfn.conditional import conditional_loss
from gfn.objectives import objective
from policy import Policy
from training.paths import RolloutScores, rescore
from training.tensor_rollout import TensorRollout


S6_CONFIG = Path(__file__).parent / "configs/s6-snp.yaml"


def test_trace_configuration():
    cfg = load_config(S6_CONFIG)["training"]
    assert cfg["compact_traces"] and cfg["trace_budget_mib"] == 6144
    assert cfg["activation_checkpoint_mib"] == 49152
    assert wide_shape(cfg) == (24, 64)
    old = {k: v for k, v in cfg.items()
           if k not in ("compact_traces", "trace_budget_mib", "activation_checkpoint_mib",
                        "wide_lineages", "wide_intervals")}
    for settings in (configure(old), normalize_checkpoint(old)):
        assert settings["compact_traces"] is False
        assert settings["trace_budget_mib"] == 1280
        assert settings["activation_checkpoint_mib"] is None
        assert wide_shape(settings) == (20, 40)
    for k, bad in (("compact_traces", 1), ("trace_budget_mib", True),
                   ("trace_budget_mib", 0), ("trace_budget_mib", 1.5),
                   ("activation_checkpoint_mib", -1), ("wide_lineages", 0),
                   ("wide_intervals", 1.5)):
        with pytest.raises(ValueError, match=k):
            configure({**cfg, k: bad})


@pytest.fixture
def model():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        try:
            torch.manual_seed(713)
            policy = Policy(8, 1, flow_prior=True, split_scale=.25, snp_bins=True, snp_mix=.5)
            for head in (policy.event[-1], policy.choices, policy.breakpoint, policy.flow_head[-1]):
                head.reset_parameters()
            yield policy
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("length,n,compact,dtype", [
    (32767, 15, True, torch.int16),
    (32768, 2, True, torch.int64),
    (25000, 16, True, torch.int64),
    (25000, 10, False, torch.int64),
])
def test_snapshot_range_and_live_state(model, length, n, compact, dtype):
    obs = Observation("limits", length, 1., 0., 0., (), ((),) * n)
    runner = TensorRollout(model, obs, 3, K=n, S=1, compact_traces=compact)
    scores = RolloutScores("cpu", limit=0)
    paths = runner.draw(2, np.random.default_rng(11), 32, scores)
    assert runner.snapshot_dtype == dtype
    assert runner.state.bits.dtype == runner.state.right.dtype == torch.int64
    for trace in (scores.trace, runner.replay_trace(paths)):
        left, right, bits, *_ = trace.fields
        assert left.dtype == right.dtype == bits.dtype == dtype
        assert right.max().item() == length
        assert bits[0, n-1, 0].item() == 1 << (n-1)
        assert bits[0, :, 0].sum().item() == obs.full


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
@pytest.mark.parametrize("budget_mib", [1, 6144])
def test_s6_snapshot_budget_after_growth(model, device, budget_mib):
    obs, = read_data(Path(__file__).parent / "data/S6/test.jsonl")
    runner = TensorRollout(model.to(device), obs, 128, grow=True, compact_traces=True,
                           trace_budget_mib=budget_mib, activation_checkpoint_mib=49152,
                           wide_shape=wide_shape(load_config(S6_CONFIG)["training"]))
    limit = (torch.cuda.get_device_properties(0).total_memory // 4 if device == "cuda"
             else 256 << 20)
    budget = min(limit, budget_mib << 20)
    for graph, k, s in [(runner, 14, 16), (runner._wider_runner(), 24, 64)]:
        assert graph.state.bits.shape == (128, k, s)
        assert graph.snapshot_dtype == torch.int16
        if device == "cuda":
            total = torch.cuda.get_device_properties(0).total_memory
            assert graph.activation_limit == min(48 << 30, total * 2 // 3)
        assert graph.policy.n_bins == len(obs.snp_edges) - 1
        # Three int16 fields plus one int64 count, pending flags and overflow.
        assert graph.trace_depth == budget // (128 * (6*k*s + 8 + obs.m + 1))


@pytest.mark.parametrize("snp_bins,length,sites,options", [
    pytest.param(True, 25000, (12278.45, 12341.37), {}, id="snp-default-shape"),
    pytest.param(False, 8, (1.45, 2.37), {"wide_shape": (18, 32)}, id="equal-bins-custom-shape"),
])
def test_growth_with_snp_conflict_and_replay_gradients(model, monkeypatch, snp_bins, length, sites, options):
    # Crossing clades {0,1} and {0,2} require a split between the two sites.
    # Bin 1 lies between them for both the SNP and equal-width policies.
    model.snp_bins = snp_bins
    obs = Observation("grow", length, 1., .00002, .000001, sites, ((1, 1), (1, 0), (0, 1)))
    runner = TensorRollout(model, obs, 4, K=3, S=1, grow=True, compact_traces=True, **options)
    wide = runner._wider_runner()
    assert wide.policy.n_bins == (len(obs.snp_edges) - 1 if snp_bins else 8)
    narrow_advance, wide_advance = runner._advance, wide._advance

    def force_split():
        # The selected physical link is retained when the narrow graph freezes.
        runner.noise.zero_()
        runner.noise[:, runner.P+1] = -1000.
        return narrow_advance()

    # Join the left piece to lineage 1, resolve the first mutation, then
    # join the right piece to lineage 2 and resolve the second mutation.
    columns = iter((1, wide.M_start, 0, wide.M_start+1, 0))

    def finish():
        wide.noise.zero_()
        wide.noise[:, next(columns, 0)] = -1000.
        return wide_advance()

    monkeypatch.setattr(runner, "_advance", force_split)
    monkeypatch.setattr(wide, "_advance", finish)
    scores = RolloutScores("cpu", limit=0)
    fresh = runner.draw(2, np.random.default_rng(17), 32, scores)
    assert all(p.size == 6 and sites[0] < p.actions[0].j < sites[1] for p in fresh)
    assert scores.trace.runner is wide
    replayed = replace(fresh[0], log_behavior=-12345.)
    for trace in (scores.trace, runner.replay_trace([replayed])):
        assert trace.runner is wide
        assert trace.fields[0].shape[1:] == options.get("wide_shape", (20, 40))
        assert all(x.dtype == torch.int16 for x in trace.fields[:3])
    batch = fresh + [replayed]

    def evaluate(cache):
        q, k, v, mask, *_ = rescore(model, batch, chunk=5, scores=cache)
        loss = objective(q, k, v, mask, "SubTB", .99)
        grads = torch.autograd.grad(loss, tuple(model.parameters()))
        return (q, k, v, mask, ((k-q)*mask).sum(1), loss, *grads)

    compact, sparse = evaluate(scores), evaluate(None)
    for actual, expected in zip(compact, sparse, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2.e-5, atol=2.e-5)
    for row, path in enumerate(fresh):
        assert compact[4][row].item() == pytest.approx(path.log_reward-path.log_behavior, abs=1.e-5)
    torch.testing.assert_close(compact[4][0], compact[4][-1])


def test_compaction_across_blocks_with_partial_batch(model, monkeypatch):
    obs = Observation("blocks", 8, 1., .01, .01, (3.9,), ((1,), (0,)))
    runner = TensorRollout(model, obs, 4, K=3, S=1, compact_traces=True)
    runner.trace_depth = 34  # 136 visited rows available, despite the 132-step tail.
    advance = runner._advance
    ticks = iter(range(136))

    def force_cycles():
        # Resolve the mutation, then split and rejoin lineage 0 for 65 cycles.
        # The second row finishes early. Two slots stay unused throughout.
        tick = next(ticks)
        runner.noise.zero_()
        if tick == 0:
            runner.noise[:, runner.M_start] = -1000.
        else:
            col = (runner.P+1 if tick % 2 else runner.P-1) if tick <= 130 else 0
            runner.noise[0, col] = -1000.
            runner.noise[1, 0] = -1000.
        return advance()

    monkeypatch.setattr(runner, "_advance", force_cycles)
    scores = RolloutScores("cpu", limit=0)
    paths = runner.draw(2, np.random.default_rng(23), 136, scores)
    assert [path.size for path in paths] == [132, 2]
    assert scores.trace.fields[0].shape == (134, 3, 1)
    replay = runner.replay_trace(paths)
    for a, b in zip(scores.trace.fields, replay.fields, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with torch.no_grad():
        fast = rescore(model, paths, chunk=31, scores=scores)
        reference = rescore(model, paths, chunk=31)
    for a, b in zip(fast[:4], reference[:4], strict=True):
        torch.testing.assert_close(a, b, rtol=2.e-5, atol=2.e-6)

    # Saving 134 visited states now exceeds the budget. Keep the exact draws.
    runner.trace_depth = 33
    ticks = iter(range(136))
    dropped = RolloutScores("cpu", limit=0)
    assert runner.draw(2, np.random.default_rng(23), 136, dropped) == paths
    assert dropped.trace is None and runner.replay_trace(paths) is None


def test_isolate_outlier_after_two_expansions(model, monkeypatch):
    # One possible breakpoint. Row 0 finishes early. Rows 1 and 2 each
    # split twice, freezing mid-window on both the K=3 and K=4 graphs.
    obs = Observation("mixed", 2, 1., 0., .01, (), ((),) * 3)
    runner = TensorRollout(model, obs, 4, K=3, S=1, compact_traces=True, grow=True,
                           wide_shape=(4, 2), overflow_shape=(5, 3))
    wide = runner._wider_runner()
    large = wide._wider_runner()

    def force(graph, middle):
        advance = graph._advance
        columns = iter(middle)

        def choose():
            graph.noise.zero_()
            graph.noise[0, 0] = -1000.
            graph.noise[1, next(columns, 0)] = -1000.
            graph.noise[2, graph.P] = -1000.
            return advance()

        monkeypatch.setattr(graph, "_advance", choose)

    force(runner, [runner.P])
    force(wide, [wide.P])
    # Row 2 exceeds K=5. Row 1 must still run beyond this polling window
    # by joining and splitting the last two pieces five times.
    force(large, [large.P-1, large.P+3] * 5)
    scores = RolloutScores("cpu", limit=0)
    fresh = runner.draw(3, np.random.default_rng(11), 64, scores)
    assert scores.trace.runner is large
    assert scores.trace.sparse_rows == (2,)
    assert fresh[0].size == 2 and fresh[1].size > large.window + 2
    for i in (1, 2):
        assert fresh[i].actions[:i+1] == (Action("R", 0, 1),) * (i+1)

    # Reverse the replay order to exercise independent row numbers in both traces.
    batch = fresh + [replace(p, log_behavior=-12345.) for p in reversed(fresh)]

    def evaluate(trace):
        traces = []
        if trace is None:
            q, k, v, mask, *_ = rescore(model, batch, chunk=7)
        else:
            q, k, v, mask, *_ = trace.rescore(batch, chunk=7, traces=traces)
            assert [t.sparse_rows for t in traces] == [(2,), (0,)]
        kl, count = conditional_loss(model, batch, q, k, pairs=64, chunk=7,
                                     rng=np.random.default_rng(17), traces=traces)
        loss = objective(q, k, v, mask, "SubTB", .99) + 10 * kl
        grads = torch.autograd.grad(loss, tuple(model.parameters()))
        return count, (q, k, v, mask, kl, *grads)

    matches, mixed = evaluate(scores.trace)
    expected, sparse = evaluate(None)
    assert matches == expected > 0
    for actual, reference in zip(mixed, sparse, strict=True):
        torch.testing.assert_close(actual, reference, rtol=3.e-5, atol=2.e-5)
