"""Exercise the standalone trainer with a custom dataset and no evaluation setup."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from configuration import parse_config, training_settings
from training import read_checkpoint


ROOT = Path(__file__).resolve().parent


def launch(work, *args, success=True):
    result = subprocess.run(
        [sys.executable, "-B", "fit.py", *args], cwd=work,
        env={k: v for k, v in os.environ.items() if not k.startswith("ARGFLOW_")},
        capture_output=True, text=True, timeout=120,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result


@pytest.fixture
def config(tmp_path):
    data = tmp_path / "observations.jsonl"
    row = dict(length=10, ne=10000., mu=1e-8, r=0., genotypes=[[1], [0], [0]])
    data.write_text("".join(json.dumps(dict(row, name=f"obs{i}", positions=[i])) + "\n"
                            for i in (1, 2)))
    (tmp_path / "storage").mkdir()
    (tmp_path / "results").symlink_to(tmp_path / "storage", target_is_directory=True)
    cfg = yaml.safe_load((ROOT / "configs/s4-conditional-5k.yaml").read_text())
    cfg.pop("evaluation", None)
    cfg.pop("seed", None)
    cfg.update(observation=str(data), seeds=[83], output_dir=str(tmp_path / "results"),
               run="trial", variant="custom")
    cfg["paths"] = dict(runs="jobs", train="models", eval="scores", fit="{variant}-s{seed}",
                        latest="resume.pt", snapshot="weights_{step:02d}.pth", history="metrics.jsonl")
    cfg["training"].update(
        device="cpu", steps=3, width=8, depth=1, batch=4, replay=0, explore=1, accum=2,
        objective="Hybrid", tb_weight=.2, flow="separate", mutation_base="physical",
        decay_steps=2, min_lr_ratio=.25, save_every=3, snapshot_every=2, log_every=3, probe_every=0,
    )
    return cfg


def test_alternate_yaml_dry_run(config, tmp_path):
    config["run"] = None
    path = tmp_path / "alternate.yaml"
    path.write_text(yaml.safe_dump(config))
    resolved = json.loads(launch(ROOT, "--config", str(path), "--dry-run").stdout)
    assert resolved["seed"] == 83 and resolved["data"] == config["observation"]
    assert Path(resolved["out"]).resolve() == tmp_path / "storage/models/custom-s83"
    assert not list((tmp_path / "storage").iterdir())


def test_standalone_fit_and_resume(config, tmp_path):
    # Isolate the default config.yaml so the real checkout and results stay untouched.
    work = tmp_path / "checkout"
    work.mkdir()
    for source in ROOT.glob("*.py"):
        shutil.copy2(source, work)
    for package in ("environment", "gfn", "likelihood", "policy", "training"):
        shutil.copytree(ROOT / package, work / package, ignore=shutil.ignore_patterns("__pycache__"))
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    out = tmp_path / "storage/jobs/trial/models/custom-s83"
    checkpoint = out / "resume.pt"
    launch(work, "--stop", "1")
    first = read_checkpoint(checkpoint)
    assert first["step"] == 1
    launch(work)
    saved = read_checkpoint(checkpoint)
    assert saved["step"] == 3 and saved["history"][:1] == first["history"]
    assert [o["name"] for o in saved["observations"]] == ["obs1", "obs2"]
    assert any(k.startswith("flow_encoder.") for k in saved["model"])
    for key, value in config["training"].items():
        assert saved["config"][key] == value, key
    assert all(r["fresh"] == 8 and "norm_sub_all" not in r for r in saved["history"])
    assert saved["history"][-1]["lr"] == pytest.approx(config["training"]["lr"] * .25)
    assert (out / "weights_02.pth").is_file() and (out / "weights_03.pth").is_file()
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert metrics == saved["history"]
    assert [row["step"] for row in metrics] == [1, 3]
    for row in metrics:
        groups = [row["grad_" + name] for name in ("encoder", "policy", "flow")]
        assert row["grad"] == pytest.approx(math.hypot(*groups))

    before = checkpoint.read_bytes()
    data = Path(config["observation"])
    data.write_text(data.read_text().replace("obs2", "changed"))
    error = launch(work, success=False)
    assert "changed" in error.stderr.lower()
    assert checkpoint.read_bytes() == before


@pytest.mark.parametrize("objective,flow,explore", [
    ("TB", "source", 1), ("DB", "detached", 0), ("VI", "shared", 0),
    ("SubTB", "action_pool", 0),
])
def test_singleton_without_replay(config, tmp_path, objective, flow, explore):
    """A single fresh path still produces finite losses, including proposal draws."""
    from training.engine import train

    config["training"].update(batch=1, accum=1, capacity=0, explore=explore, objective=objective,
                              tb_weight=0, flow=flow, snapshot_every=0, steps=2)
    cfg = parse_config(yaml.safe_dump(config))
    settings = training_settings(83, config=cfg)
    _, history = train(settings)
    assert len(history) == 1 and math.isfinite(history[0]["loss"])
    out = Path(settings["out"])
    assert list(out.glob("weights_*.pth")) == [out / "weights_02.pth"]


def test_quiet_resume_and_optional_probes(config, monkeypatch, capsys):
    from training import engine

    calls = []
    objective = engine.objective

    def track(*args):
        calls.append(args[4])
        return objective(*args)

    monkeypatch.setattr(engine, "objective", track)
    config["training"].update(log_every=0, probe_every=1, steps=5)
    cfg = parse_config(yaml.safe_dump(config))
    settings = training_settings(83, config=cfg)
    out = Path(settings["out"])
    _, history = engine.train(settings, stop=2)
    assert not history and not capsys.readouterr().out
    assert not (out / "metrics.jsonl").exists()
    assert calls == ["Hybrid"] * 4
    checkpoint = out / "resume.pt"
    assert engine.checkpoint_step(read_checkpoint(checkpoint)) == 2

    _, rows = engine.train(dict(log_every=4, probe_every=3), resume=checkpoint)
    assert [r["step"] for r in rows] == [3, 4, 5]
    assert ["norm_sub_all" in r for r in rows] == [True, False, False]
    assert calls.count("TB") == calls.count("SubTB") == 2
    assert len(capsys.readouterr().out.splitlines()) == 2
    assert engine.checkpoint_step(read_checkpoint(checkpoint)) == 5


def test_logging_recovers_interrupted_file(config):
    from training import engine

    config["training"].update(log_every=2, steps=5)
    cfg = parse_config(yaml.safe_dump(config))
    settings = training_settings(83, config=cfg)
    out = Path(settings["out"])
    engine.train(settings, stop=3)
    log = out / "metrics.jsonl"
    with log.open("a") as stream:
        stream.write('{"step": 4')
    _, history = engine.train({}, resume=out / "resume.pt")
    assert [r["step"] for r in history] == [2, 3, 4, 5]
    assert [json.loads(line) for line in log.read_text().splitlines()] == history


def test_single_seed_and_literal_fit_directory(config):
    config["seed"], = config.pop("seeds")
    config["paths"]["fit"] = "my-model"
    cfg = parse_config(yaml.safe_dump(config))
    assert cfg["seeds"] == [config["seed"]]
    settings = training_settings(config["seed"], config=cfg)
    assert Path(settings["out"]) == Path(config["output_dir"]) / "jobs/trial/models/my-model"


@pytest.mark.parametrize("paths", [
    dict(fit="same-for-all"), dict(fit="../{seed}"), dict(fit="{invalid}/{seed}"),
    dict(latest="metrics.jsonl"), dict(snapshot="weights.pt"), dict(latest="weights_01.pth"),
])
def test_conflicting_paths_are_rejected(config, paths):
    config["seeds"] = [3, 4]
    config["paths"].update(paths)
    with pytest.raises(ValueError, match="paths"):
        parse_config(yaml.safe_dump(config))


def test_only_current_fit_and_observation_are_permitted(config, tmp_path):
    from fit import TrainingFiles

    guard = TrainingFiles(config)
    guard.select(tmp_path / "results/train/83/custom")
    guard("open", (config["observation"],))
    guard("open", (str(tmp_path / "storage/train/83/custom/latest.pt"),))
    with pytest.raises(PermissionError):
        guard("open", (str(tmp_path / "storage/train/84/custom/latest.pt"),))
    guard.select(ROOT / "83/custom")
    guard("open", (str(ROOT / "fit.py"),))
    config["observation"] = str(tmp_path / "truth/labels.jsonl")
    with pytest.raises(PermissionError):
        TrainingFiles(config)("open", (config["observation"],))
