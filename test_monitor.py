"""Cross-check the lightweight checkpoint monitor against full tree scoring."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

import biology
from configuration import ROOT, load_config, parse_config, training_settings
from environment import State
from evaluation import monitor
from training import network, read_checkpoint
from training.engine import train


def test_both_rmse_estimators_match_full_evaluation():
    obs = json.loads((ROOT / "data/S4/test.jsonl").read_text())
    events = json.loads((ROOT / "data/S4/truth/test.jsonl").read_text())["events"]
    truth = biology.project(obs, events)
    shifted = biology.project(obs, [dict(e, dt=e["dt"] * 1.3) for e in events])
    draws = [truth, shifted]
    weights = [.08, .92]
    expected = [biology.evaluate(truth, draws, w)[0]["tmrca_rmse"]
                for w in ([.5, .5], weights)]
    assert monitor.tmrca_rmse(truth, draws, weights) == pytest.approx(expected)


def test_checkpoint_monitor(tmp_path, monkeypatch, capsys):
    ck = tmp_path / "model.pt"
    cfg = training_settings(17, config=load_config(ROOT / "configs/s4-conditional-5k.yaml"))
    cfg.update(data="data/S4/test.jsonl", width=8, depth=1, wide_lineages=21, wide_intervals=56)
    make_runner = monitor.make_runner

    def check_runner(*args, **kwargs):
        assert kwargs["wide_shape"] == (21, 56)
        return make_runner(*args, **kwargs)

    monkeypatch.setattr(monitor, "make_runner", check_runner)
    payload = dict(config=cfg, model=network(cfg).state_dict(), step=1000)
    torch.save(payload, ck)
    history = tmp_path / "monitor.jsonl"
    monkeypatch.setattr(sys, "argv", ["monitor", str(ck), "--draws", "7", "--batch", "4"])
    with torch.random.fork_rng(devices=[]):
        monitor.main()
        row = json.loads(history.read_text())
        assert row["n"] == 7 and row["step"] == 1000 and row["seed"] == cfg["seed"]
        assert 1 <= row["ess"] <= 7 and row["ess_frac"] == pytest.approx(row["ess"]/7)
        assert 1/7 <= row["max_weight"] <= 1 and row["logw_var"] >= 0
        assert np.isfinite(row["log_z"])
        assert row["direct_tmrca_rmse"] > 0 and row["snis_tmrca_rmse"] > 0
        line, = capsys.readouterr().out.splitlines()
        assert all(label in line for label in ("eval", "ESS/N", "Var(log w)", "max w",
                                               "log Z", "TMRCA RMSE", "direct", "SNIS"))
        with history.open("a") as stream:
            stream.write('{"step": 2000')
        monitor.main()
        assert json.loads(history.read_text()) == row

        # Reproduce the tensor runner's exported clocks on CPU. Supplying
        # clocks must give the same timed histories as sparse reconstruction.
        sparse = monitor.rollout

        def with_clocks(*args, clock_rates, **kwargs):
            paths = sparse(*args, **kwargs)
            for p in paths:
                state = State.initial(p.obs)
                rates = []
                for a in p.actions:
                    rates.append(state.rate)
                    state = state.step(a)
                clock_rates.append(rates)
            return paths

        with monkeypatch.context() as patch:
            patch.setattr(monitor, "rollout", with_clocks)
            assert monitor.evaluate(ck, 7, 4, 561210) == row

        # The observation alone must give identical weight diagnostics.
        data = tmp_path / "test.jsonl"
        data.write_bytes((ROOT / cfg["data"]).read_bytes())
        cfg["data"] = str(data)
        torch.save(payload, ck)
        assert monitor.evaluate(ck, 7, 4, 561210) == dict(
            row, direct_tmrca_rmse=None, snis_tmrca_rmse=None)


def test_monitor_replaces_repeated_step(tmp_path):
    path = tmp_path / "monitor.jsonl"
    for step, n in [(1000, 128), (2000, 64), (2000, 128)]:
        monitor.record(path, dict(step=step, n=n))
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        dict(step=1000, n=128), dict(step=2000, n=128)]


def test_fit_launches_an_isolated_monitor_between_updates(tmp_path):
    cfg = load_config(ROOT / "configs/s4-conditional-5k.yaml")
    cfg.update(seeds=[13], observation="data/S4/test.jsonl", run=None,
               output_dir=str(tmp_path), variant="default")
    cfg["training"].update(device="cpu", steps=3, batch=4, width=8, depth=1,
                           replay=0, log_every=1, snapshot_every=0)
    cfg["evaluation"].update(monitor_every=2, draws=7, batch=4)
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(cfg))
    run = subprocess.run(
        [sys.executable, "-B", "fit.py", "--config", str(path)], cwd=ROOT,
        env={k: v for k, v in os.environ.items() if k != "ARGFLOW_RUN"},
        capture_output=True, text=True, timeout=120, check=True,
    )
    out = tmp_path / "train/13/default"
    assert (out / "step000002.pt").is_file()
    summary = json.loads((out / "monitor.jsonl").read_text())
    assert summary["step"] == 2 and summary["n"] == 7
    assert summary["snis_tmrca_rmse"] is not None
    assert run.stdout.count("TMRCA RMSE") == 1
    assert run.stdout.count("ESS/N") == 4
    # Subsequent training is independent of the evaluator's draws and labels.
    settings = training_settings(13, config=cfg, out=tmp_path / "reference")
    reference, _ = train(settings)
    saved = read_checkpoint(out / "latest.pt")
    torch.testing.assert_close(saved["model"], reference.state_dict(), rtol=0, atol=0)
    assert all("snis_tmrca_rmse" not in row for row in saved["history"])


def test_monitor_settings():
    cfg = load_config()
    del cfg["evaluation"]["monitor_every"]
    assert parse_config(yaml.safe_dump(cfg))["evaluation"]["monitor_every"] == 1000
    cfg["evaluation"]["monitor_every"] = 0
    assert parse_config(yaml.safe_dump(cfg))["evaluation"]["monitor_every"] == 0
    cfg["evaluation"]["monitor_every"] = -1
    with pytest.raises(ValueError, match="monitor_every"):
        parse_config(yaml.safe_dump(cfg))
    cfg["evaluation"]["monitor_every"] = 1
    cfg["paths"]["history"] = "monitor.jsonl"
    with pytest.raises(ValueError, match="reserved"):
        parse_config(yaml.safe_dump(cfg))
