"""Check the YAML, Slurm array, checkpoint recovery and GPU selection."""
import json
import os
import subprocess
import sys

import pytest
import torch
import yaml

import sample
from configuration import CONFIG, load_config, training_settings
from training.engine import configure


def test_release_settings():
    cfg = configure(training_settings(17))
    assert cfg["variant"] == "B" and cfg["device"] == "cuda"
    assert cfg["steps"] == cfg["decay_steps"] == 5000
    assert (cfg["objective"], cfg["flow"], cfg["lam"], cfg["tb_weight"]) == ("SubTB", "shared", .99, 0.)
    assert cfg["lr"] == .001 and cfg["flow_lr"] == .002 and cfg["clip"] == 10.
    assert (cfg["batch"], cfg["capacity"], cfg["replay"]) == (8, 256, 2)
    assert cfg["replay_mode"] == "high_weight" and cfg["replay_top_fraction"] == .10
    assert sum(p.numel() for p in sample.network(cfg).parameters()) == 42383
    assert training_settings(17, device="cpu")["device"] == "cpu"
    assert training_settings(17)["device"] == "cuda"


def test_config_rejects_mistakes(tmp_path):
    bad = yaml.safe_load(CONFIG.read_text())
    bad["training"]["lambda"] = bad["training"].pop("lam")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="lam"):
        load_config(path)
    for setting in [dict(lam=1.1), dict(replay_top_fraction=.001), dict(replay=8),
                    dict(arm="G6"), dict(explore=1), dict(tb_weight=.01)]:
        with pytest.raises(ValueError):
            configure(dict(training_settings(17), **setting))


def test_slurm_array():
    script = sample.ROOT / "train.sbatch"
    assert f"#SBATCH --array=0-{len(sample.SEEDS)-1}\n" in script.read_text()
    env = dict(os.environ, SLURM_SUBMIT_DIR=str(sample.ROOT))
    for task, seed in enumerate(sample.SEEDS):
        env["SLURM_ARRAY_TASK_ID"] = str(task)
        args = subprocess.check_output(["bash", str(script), "--dry-run"], env=env, text=True)
        settings = json.loads(args)
        assert (settings["seed"], settings["device"], settings["steps"]) == (seed, "cuda", 5000)
    env["SLURM_ARRAY_TASK_ID"] = str(len(sample.SEEDS))
    run = subprocess.run(["bash", str(script), "--dry-run"], env=env, capture_output=True, text=True)
    assert run.returncode != 0 and "invalid choice" in run.stderr


def test_frozen_inputs():
    ref = json.loads((sample.ROOT / 'reference/e51.json').read_text())
    assert sample.sha(sample.OBS) == ref['observation']
    assert sample.sha(sample.TRUTH) == ref['truth']


def test_cpu_resume_and_replay(tmp_path):
    cmd = [sys.executable, '-B', 'fit.py', '--seed', '17', '--device', 'cpu',
           '--test-dir', str(tmp_path), '--stop']
    for step in (32, 33):
        subprocess.run(cmd + [str(step)], cwd=sample.ROOT, check=True)
    saved = sample.read_checkpoint(tmp_path / '17/B/latest.pt')
    rows = saved['history']
    assert saved['step'] == len(rows) == 33
    assert saved['scheduler']['last_epoch'] == 33
    assert saved['config']['decay_steps'] == 5000
    assert all((r['fresh'], r['replayed']) == (8, 0) for r in rows[:32])
    assert (rows[-1]['fresh'], rows[-1]['replayed']) == (6, 2)
    assert len(saved['replay']['items']) == 256
    assert rows[-1]['lr'] == pytest.approx(.0009999090447900235)


def test_cuda_launch(tmp_path):
    cmd = [sys.executable, '-B', 'fit.py', '--seed', '17', '--device', 'cuda',
           '--test-dir', str(tmp_path), '--stop']
    run = subprocess.run(cmd + ['1'], cwd=sample.ROOT, capture_output=True, text=True)
    ck = tmp_path / '17/B/latest.pt'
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
