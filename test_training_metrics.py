"""Check the live importance diagnostics and clipping rates on CPU."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from configuration import load_config, training_settings
from environment import Observation
from likelihood.history import Episode
from training import engine
from training.metrics import policy_summary, weight_summary


def test_memory_metrics_without_procfs(tmp_path, monkeypatch):
    status = tmp_path / "missing"
    assert engine._memory_metrics(torch.device("cpu"), status) == {}
    # Exercise CUDA reporting even when the tests run on a CPU-only host.
    device = torch.device("cuda:1")
    def counter(mib):
        def read(selected):
            assert selected == device
            return mib * 2**20
        return read

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", counter(64))
    monkeypatch.setattr(torch.cuda, "memory_allocated", counter(8))
    monkeypatch.setattr(torch.cuda, "memory_reserved", counter(32))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", counter(72))
    assert engine._memory_metrics(device, status) == dict(
        memory_mb=64, gpu_allocated_mib=8, gpu_reserved_mib=32, gpu_peak_reserved_mib=72)


def test_weight_summary_uses_log_mean_and_sample_variance():
    # Absolute weights would overflow. Relative weights are exactly 1:3.
    logw = 1000. + np.log([1., 3.])
    w, stats = weight_summary(logw)
    np.testing.assert_allclose(w, [.25, .75])
    assert stats == pytest.approx(dict(
        n=2, ess=1.6, ess_frac=.8, max_weight=.75,
        log_z=1000. + math.log(2.), logw_var=math.log(3.)**2 / 2,
    ))
    _, single = weight_summary(np.array([-1000.]))
    assert single["logw_var"] is None
    assert single["ess_frac"] == single["max_weight"] == 1.
    json.dumps(single, allow_nan=False)


def test_policy_weights_separate_observations_and_exclude_exploration():
    a, b = [Observation(name, 10, 1., 0., 0., (), ((), ())) for name in ("a", "b")]
    prior = Episode(a, (), -1., -2000., "proposal")
    assert policy_summary([prior]) == {"n": 0}
    paths = [Episode(a, (), -3., -2.), Episode(a, (), -4., -3.)]
    single = policy_summary(paths + [prior])
    assert single["n"] == 2 and single["ess_frac"] == pytest.approx(1.)
    assert single["log_z"] == pytest.approx(-1.)
    mixed = policy_summary(paths + [prior, Episode(b, (), -100., -1.)])
    assert mixed["n"] == 3 and "log_z" not in mixed
    assert mixed["by_observation"]["a"] == single
    assert mixed["by_observation"]["b"]["log_z"] == pytest.approx(-99.)


@pytest.fixture
def settings(tmp_path):
    data = tmp_path / "panel.jsonl"
    panel = Observation("tiny", 10, 10000., 1e-8, 0., (1,), ((1,), (0,), (0,)))
    data.write_text(json.dumps(panel.to_dict()) + "\n")
    cfg = load_config(Path(__file__).parent / "configs/s4-conditional-5k.yaml")
    cfg.update(observation=str(data), seeds=[83])
    cfg["training"].update(
        steps=8, decay_steps=8, width=8, depth=1, objective="SubTB", tb_weight=0.,
        flow="shared", rollout_backend="auto", batch=4, accum=2, explore=1, replay=1,
        capacity=8, replay_mode="high_weight", replay_top_fraction=.1,
        save_every=2, snapshot_every=0, log_every=1, probe_every=0,
    )
    return training_settings(83, device="cpu", out=tmp_path / "fit", config=cfg)


def test_memory_metrics_in_logged_rows(settings, tmp_path, monkeypatch):
    status = tmp_path / "status"
    status.write_bytes(b"VmSize: 8990 kB\nVmHWM:\t4096 kB\nVmRSS:\t1536 kB\n")
    sample = engine._memory_metrics
    monkeypatch.setattr(engine, "_memory_metrics", lambda device: sample(device, status))
    _, history = engine.train(settings, stop=1)
    log = Path(settings["out"]) / settings["files"]["history"]
    row = json.loads(log.read_text())
    assert row == history[0]
    assert row["host_rss_mib"] == 1.5 and row["host_peak_rss_mib"] == 4.
    assert "memory_mb" not in row and not any(k.startswith("gpu_") for k in row)


def test_metrics_use_current_updates_policy_draws_only(settings, monkeypatch, capsys):
    draws = []
    rollout = engine.rollout

    def record(*args, **kwargs):
        paths = rollout(*args, **kwargs)
        draws.extend(p for p in paths if p.source == "policy")
        return paths

    monkeypatch.setattr(engine, "rollout", record)
    _, rows = engine.train(settings, stop=2)
    assert all(row["update_seconds"] > 0 for row in rows)
    assert rows[-1]["seconds"] == pytest.approx(sum(row["update_seconds"] for row in rows))
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    for label in ("loss", "ESS/N", "Var(log w)", "max w", "log Z", "grad", "clip"):
        assert label in lines[-1]
    # Two microbatches per update. The FIFO is full after update one.
    assert [(r["fresh"], r["replayed"], r["n"]) for r in rows] == [(8, 0, 6), (6, 2, 4)]
    for row, paths in zip(rows, [draws[:6], draws[6:]]):
        expected = policy_summary(paths)
        assert {k: row[k] for k in expected} == pytest.approx(expected)


@pytest.mark.parametrize("mode,limit", [("global", .24), ("independent", .215)])
def test_clip_rates_count_every_update_across_pause_and_resume(settings, tmp_path, mode, limit):
    settings.update(clip_mode=mode, clip=limit)
    reference, every = engine.train(dict(settings, out=str(tmp_path / "reference")))
    _, paused = engine.train(dict(settings, log_every=3), stop=4)
    checkpoint = tmp_path / "fit" / settings["files"]["latest"]
    model, rows = engine.train({}, resume=checkpoint)
    assert [r["step"] for r in rows] == [3, 4, 6, 8]
    assert rows[:2] == paused
    start = 0
    for row in rows:
        window = every[start:row["step"]]
        start = row["step"]
        assert row["clip_updates"] == len(window)
        assert row["grad"] == pytest.approx(window[-1]["grad"])
        if mode == "global":
            flags = [r["grad"] > limit for r in window]
            assert not any(k.startswith("clip_fraction_") for k in row)
        else:
            groups = ("encoder", "policy", "flow")
            flags = [any(r["grad_" + g] > limit for g in groups) for r in window]
            for g in groups:
                rate = np.mean([r["grad_" + g] > limit for r in window])
                assert row["clip_fraction_" + g] == pytest.approx(rate)
        assert row["clip_fraction"] == pytest.approx(np.mean(flags))
    # Logging frequency and recovery must leave the fitted weights unchanged.
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_recovery_keeps_partial_clip_window(settings, tmp_path, monkeypatch):
    """A crash between reports must retain the two already completed updates."""
    settings.update(log_every=3, clip_mode="global", clip=.24)
    save = engine.atomic_save
    checkpoint = tmp_path / "fit" / settings["files"]["latest"]

    def interrupt(payload, path):
        save(payload, path)
        if path == checkpoint and payload["step"] == 2:
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(engine, "atomic_save", interrupt)
        with pytest.raises(InterruptedError):
            engine.train(settings)
    _, resumed = engine.train({}, resume=checkpoint, stop=3)
    _, uninterrupted = engine.train(dict(settings, out=str(tmp_path / "reference")), stop=3)
    assert resumed[0]["clip_updates"] == 3
    assert resumed[0]["clip_fraction"] == uninterrupted[0]["clip_fraction"]
