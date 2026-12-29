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
from configuration import (CONFIG, load_config, normalize_checkpoint, parse_config,
                           prefer_conda_packages, training_settings)
from evaluation.run import evaluation_plan, validate_inputs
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


def test_default_s6_uses_plain_subtb():
    cfg = load_config()
    profile = load_config(CONFIG.parent / "configs/s6-snp.yaml")
    assert cfg["seeds"] == [1]
    assert cfg["variant"] == "subtb"
    assert cfg["observation"] == profile["observation"]
    assert cfg["evaluation"] == profile["evaluation"]
    tr = cfg["training"]
    assert tr == dict(profile["training"], conditional_weight=0., log_every=1, progress_every=10)
    assert (tr["objective"], tr["lam"]) == ("SubTB", .99)
    assert tr["conditional_weight"] == tr["tb_weight"] == 0.
    assert tr["ess_weight"] == tr["ess_gamma"] == tr["ess_prefix_mix"] == 0.
    assert (tr["snp_bins"], tr["split_scale"], tr["replay_mode"]) == (True, .25, "high_weight")
    assert (tr["log_every"], tr["progress_every"]) == (1, 10)


def test_retired_settings_only_accepted_when_disabled_in_old_checkpoints():
    tr = training_settings(1)
    old = dict(tr, ess_window=0, replay_gamma=0.)
    del old["progress_every"]
    assert normalize_checkpoint(old) == dict(tr, progress_every=None)
    for key, value in (("ess_window", 4096), ("replay_gamma", .1)):
        with pytest.raises(ValueError, match=key):
            normalize_checkpoint({**old, key: value})
        with pytest.raises(ValueError, match=key):
            configure({**tr, key: value})
        cfg = yaml.safe_load(CONFIG.read_text())
        cfg["training"][key] = value
        with pytest.raises(ValueError, match=key):
            parse_config(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="replay_mode"):
        configure(dict(tr, replay_mode="adaptive"))


def recovery_path(base, config_path):
    cfg = load_config(config_path)
    settings = training_settings(cfg["seeds"][0], train_dir=base, config=cfg)
    return Path(settings["out"]) / settings["files"]["latest"]


def test_config_rejects_mistakes(tmp_path):
    bad = yaml.safe_load(CONFIG.read_text())
    bad["training"]["lambda"] = bad["training"].pop("lam")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="lam"):
        load_config(path)
    settings = dict(training_settings(sample.SEEDS[0]), batch=8, replay=2, capacity=256, explore=0)
    for setting in [dict(rollout_backend="unknown"), dict(lam=1.1), dict(replay_top_fraction=.001), dict(replay=8),
                    dict(objective="invalid"), dict(explore=7), dict(tb_weight=.01),
                    dict(flow="invalid"), dict(clip_mode="invalid"), dict(accum=0), dict(decay_steps=0),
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


@pytest.mark.parametrize("panel,other,reference", [("S4", "S5", "e51.json"), ("S5", "S4", "s5.json")])
def test_frozen_inputs(panel, other, reference, tmp_path):
    data = sample.ROOT / "data"
    obs = data / panel / "test.jsonl"
    truth = data / panel / "truth/test.jsonl"
    ref = json.loads((sample.ROOT / "reference" / reference).read_text())
    assert sample.sha(obs) == ref["observation"]
    assert sample.sha(truth) == ref["truth"]
    validate_inputs(obs, truth)

    with pytest.raises(ValueError):
        validate_inputs(obs, data / other / "truth/test.jsonl")

    # A matching panel name alone cannot identify the frozen genealogy.
    changed = json.loads(truth.read_text())
    changed["events"][0]["dt"] *= 2
    replacement = tmp_path / panel / "truth/test.jsonl"
    replacement.parent.mkdir(parents=True)
    replacement.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        validate_inputs(obs, replacement)


def test_named_evaluation_uses_trained_panel(tmp_path, monkeypatch):
    cfg = load_config()
    cfg["training"]["clip_mode"] = "independent"
    cfg.update(output_dir=str(tmp_path), seeds=[11, 12], variant="default",
               observation="data/S5/test.jsonl", run="experiment")
    monkeypatch.setattr("configuration.load_config", lambda: cfg)
    for seed in cfg["seeds"]:
        saved = training_settings(seed, config=cfg)
        saved.update(data="data/S4/test.jsonl", steps=777)
        del saved["clip_mode"]  # Older checkpoints always used global clipping.
        del saved["wide_lineages"], saved["wide_intervals"]
        fit = Path(saved["out"])
        fit.mkdir(parents=True)
        (fit / "sources.json").write_text("{}")
        (fit / "config.json").write_text(json.dumps(saved))

    out, plan = evaluation_plan()
    assert out == tmp_path / cfg["paths"]["runs"] / "experiment"
    assert plan["observation"] == "data/S4/test.jsonl"
    assert plan["truth"] == "data/S4/truth/test.jsonl"
    assert plan["updates"] == 777
    assert plan["arms"]["default"]["clip_mode"] == "global"
    assert plan["arms"]["default"]["wide_lineages"] == 20
    assert plan["arms"]["default"]["wide_intervals"] == 40
    assert plan["evaluation"] == cfg["evaluation"]
    assert cfg["observation"] == "data/S5/test.jsonl"

    saved["data"] = "data/S5/test.jsonl"
    (fit / "config.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Inconsistent observations"):
        evaluation_plan()


def test_cpu_resume_and_replay(tmp_path):
    # Use the small panel for 32 CPU updates, independent of the active GPU fit.
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["observation"] = "data/S4/test.jsonl"
    cfg["training"].update(wide_lineages=22, wide_intervals=48,
                           batch=8, accum=1, capacity=256, replay=2, explore=0,
                           rollout_backend="sparse", log_every=25, progress_every=None,
                           replay_mode="high_weight", steps=5000, decay_steps=None)
    path = tmp_path / "replay.yaml"
    path.write_text(yaml.safe_dump(cfg))
    cmd = [sys.executable, '-B', 'fit.py', '--seed-index', '0', '--device', 'cpu',
           '--config', str(path), '--test-dir', str(tmp_path), '--stop']
    for step in (32, 33):
        subprocess.run(cmd + [str(step)], cwd=sample.ROOT, check=True)
    saved = sample.read_checkpoint(recovery_path(tmp_path, path))
    rows = saved['history']
    assert saved['step'] == 33
    assert [row['step'] for row in rows] == [25, 32, 33]
    assert all({"conditional_kl", "ess_loss", "ess_beta", "ess_tempered"}.isdisjoint(row)
               for row in rows)
    assert saved['scheduler']['last_epoch'] == 33
    assert saved['config']['decay_steps'] == 5000
    assert (saved['config']['wide_lineages'], saved['config']['wide_intervals']) == (22, 48)
    assert all((r['fresh'], r['replayed']) == (8, 0) for r in rows[:-1])
    assert (rows[-1]['fresh'], rows[-1]['replayed']) == (6, 2)
    assert len(saved['replay']['items']) == 256
    assert rows[-1]['lr'] == pytest.approx(.0009999090447900235)


def test_cuda_launch(tmp_path):
    # Exercise CLI recovery even on cards too small for the full S6 profile.
    path = CONFIG.parent / 'configs/s4-adaptive-ess-5k.yaml'
    cmd = [sys.executable, '-B', 'fit.py', '--config', str(path), '--seed-index', '0', '--device', 'cuda',
           '--test-dir', str(tmp_path), '--stop']
    run = subprocess.run(cmd + ['1'], cwd=sample.ROOT, capture_output=True, text=True)
    ck = recovery_path(tmp_path, path)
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
