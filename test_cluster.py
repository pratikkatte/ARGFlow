"""Check the YAML, Slurm array, checkpoint recovery and GPU selection."""
import json
import os
from pathlib import Path
import site
import subprocess
import sys

import pytest
import torch
import yaml

import sample
from configuration import CONFIG, load_config, prefer_conda_packages, training_settings
from training.engine import configure


def test_conda_torch_precedes_user_install(tmp_path, monkeypatch):
    user = str(tmp_path / "user-site")
    packages = tmp_path / "env-site"
    project = str(sample.ROOT)
    original = [project, user, str(packages)]
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "path", original.copy())
    monkeypatch.setattr(site, "getusersitepackages", lambda: user)
    monkeypatch.setattr(site, "getsitepackages", lambda prefixes: [str(packages)])
    (packages / "torch").mkdir(parents=True)
    prefer_conda_packages()
    assert sys.path == original
    (tmp_path / "conda-meta").mkdir()
    prefer_conda_packages()
    assert sys.path == original
    (packages / "torch/__init__.py").touch()
    prefer_conda_packages()
    prefer_conda_packages()
    assert sys.path == [project, str(packages), user]


def test_configured_settings():
    config = load_config()
    seed = config["seeds"][0]
    cfg = configure(training_settings(seed))
    assert cfg["variant"] == config["variant"]
    assert cfg["seed"] == seed
    assert all(cfg[key] == value for key, value in config["training"].items())
    assert cfg["files"]["latest"] == config["paths"]["latest"]
    assert sum(p.numel() for p in sample.network(cfg).parameters()) > 0
    assert training_settings(seed, device="cpu")["device"] == "cpu"
    assert training_settings(seed)["device"] == config["training"]["device"]


def recovery_path(base):
    settings = training_settings(sample.SEEDS[0], train_dir=base)
    return Path(settings["out"]) / settings["files"]["latest"]


def test_config_rejects_mistakes(tmp_path):
    bad = yaml.safe_load(CONFIG.read_text())
    bad["training"]["lambda"] = bad["training"].pop("lam")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="lam"):
        load_config(path)
    settings = dict(training_settings(sample.SEEDS[0]), batch=8, replay=2, explore=0)
    for setting in [dict(rollout_backend="unknown"), dict(lam=1.1), dict(replay_top_fraction=.001), dict(replay=8),
                    dict(objective="invalid"), dict(explore=7), dict(tb_weight=.01),
                    dict(flow="invalid"), dict(accum=0), dict(decay_steps=0),
                    dict(min_lr_ratio=1.1), dict(objective="VI", replay=1)]:
        with pytest.raises(ValueError):
            configure(dict(settings, **setting))


def test_slurm_array(tmp_path):
    from unittest.mock import patch
    import submit_train

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.pop("seed", None)
    cfg.update(seeds=[91, 3], all_seeds=True)
    path = tmp_path / "array config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    options = ["--config", str(path), "--device", "cpu"]
    with patch("submit_train.subprocess.run") as submit:
        submit_train.main(options)
        submit.assert_called_once_with(
            ["sbatch", "--parsable", "--array=0-1", "train.sbatch", *options],
            cwd=sample.ROOT, check=True)

    script = sample.ROOT / "train.sbatch"
    assert "#SBATCH --array" not in script.read_text()
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(sample.ROOT))
    env.pop("SLURM_ARRAY_TASK_ID", None)
    command = ["bash", str(script), *options, "--dry-run"]
    fits = json.loads(subprocess.check_output(command, env=env, text=True))
    assert [fit["seed"] for fit in fits] == cfg["seeds"]
    for task, seed in enumerate(cfg["seeds"]):
        env["SLURM_ARRAY_TASK_ID"] = str(task)
        settings = json.loads(subprocess.check_output(command, env=env, text=True))
        assert (settings["seed"], settings["device"]) == (seed, "cpu")
    env["SLURM_ARRAY_TASK_ID"] = str(len(cfg["seeds"]))
    run = subprocess.run(command, env=env, capture_output=True, text=True)
    assert run.returncode != 0 and "invalid choice" in run.stderr


def test_frozen_inputs():
    ref = json.loads((sample.ROOT / 'reference/e51.json').read_text())
    assert sample.sha(sample.OBS) == ref['observation']
    assert sample.sha(sample.TRUTH) == ref['truth']


def test_cpu_resume_and_replay(tmp_path):
    # Fill the replay buffer at update 32, just before resuming.
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["training"].update(batch=8, accum=1, capacity=256, replay=2, explore=0, replay_mode="high_weight")
    path = tmp_path / "replay.yaml"
    path.write_text(yaml.safe_dump(cfg))
    cmd = [sys.executable, '-B', 'fit.py', '--seed-index', '0', '--device', 'cpu',
           '--config', str(path), '--test-dir', str(tmp_path), '--stop']
    for step in (32, 33):
        subprocess.run(cmd + [str(step)], cwd=sample.ROOT, check=True)
    saved = sample.read_checkpoint(recovery_path(tmp_path))
    rows = saved['history']
    assert saved['step'] == 33
    assert [row['step'] for row in rows] == [25, 32, 33]
    assert saved['scheduler']['last_epoch'] == 33
    assert saved['config']['decay_steps'] == 5000
    assert all((r['fresh'], r['replayed']) == (8, 0) for r in rows[:-1])
    assert (rows[-1]['fresh'], rows[-1]['replayed']) == (6, 2)
    assert len(saved['replay']['items']) == 256
    assert rows[-1]['lr'] == pytest.approx(.0009999090447900235)


def test_cuda_launch(tmp_path):
    cmd = [sys.executable, '-B', 'fit.py', '--seed-index', '0', '--device', 'cuda',
           '--test-dir', str(tmp_path), '--stop']
    run = subprocess.run(cmd + ['1'], cwd=sample.ROOT, capture_output=True, text=True)
    ck = recovery_path(tmp_path)
    if not torch.cuda.is_available():
        assert run.returncode and 'CUDA requested but unavailable' in run.stderr
        assert not ck.exists()
        return
    assert run.returncode == 0, run.stderr
    subprocess.run(cmd + ['2'], cwd=sample.ROOT, check=True)
    saved = sample.read_checkpoint(ck)
    assert saved['step'] == 2 and saved['config']['device'] == 'cuda'
    assert saved['history'][-1]['memory_mb'] > 0
    assert saved['cuda_rng'] is not None
