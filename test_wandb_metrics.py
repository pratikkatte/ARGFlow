"""Exercise the W&B follower without a network connection or credentials."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

import wandb_metrics
from configuration import ROOT


class Recorder:
    def __init__(self):
        self.summary = {}
        self.axes = {}
        self.logged = []

    def define_metric(self, name, step_metric=None):
        self.axes[name] = step_metric

    def log(self, values):
        self.logged.append(values)
        self.summary.update(values)


def test_follow_partial_tail_and_late_evaluation(tmp_path, monkeypatch):
    fit = tmp_path / "fit"
    fit.mkdir()
    history = fit / "custom.jsonl"
    history.write_text('{"step": 10, "loss": 5.0}\n{"step": 20')
    run = Recorder()
    with (tmp_path / "fit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        def advance(_):
            assert run.logged == [{"train/step": 10, "train/loss": 5.0}]
            with history.open("a") as stream:
                stream.write(', "loss": 3.0}\n')
            (fit / "monitor.jsonl").write_text('{"step": 10, "direct_tmrca_rmse": 1.25}\n')
            fcntl.flock(lock, fcntl.LOCK_UN)

        monkeypatch.setattr(wandb_metrics.time, "sleep", advance)
        wandb_metrics.stream(run, fit, history.name, follow=True)
    assert run.axes["train/*"] == "train/step"
    assert run.axes["eval/*"] == "eval/step"
    assert run.logged[1:] == [{"train/step": 20, "train/loss": 3.0},
                              {"eval/step": 10, "eval/direct_tmrca_rmse": 1.25}]
    # The resumed run already has those rows in its summary.
    (fit / "monitor.jsonl").write_text('{"step": 10}\n{"step": 20, "ess": 3}\n')
    wandb_metrics.stream(run, fit, history.name, follow=False)
    assert len(run.logged) == 4 and run.logged[-1] == {"eval/step": 20, "eval/ess": 3}


def test_metric_units_and_panels():
    row = dict(step=50, memory_mb=57344, clip_fraction=.75, host_rss_mib=2048,
               by_observation={"custom-name": dict(ess_frac=.125, max_weight=.25, logw_var=None)})
    values = wandb_metrics.metrics(row, "train")
    assert values["train/gpu_peak_allocated_gib"] == 56
    assert values["train/host_rss_mib"] == 2048
    assert values["train/clip_fraction_pct"] == 75
    assert all("custom-name" not in key for key in values)
    panel = next(key.rsplit("/", 1)[0] for key in values if key.startswith("train/panel_"))
    assert values[f"{panel}/ess_frac_pct"] == 12.5
    assert values[f"{panel}/max_weight_pct"] == 25
    assert f"{panel}/logw_var" not in values


def test_history_named_monitor_without_evaluation(tmp_path):
    (tmp_path / "monitor.jsonl").write_text('{"step": 5, "loss": 1.0}\n')
    run = Recorder()
    wandb_metrics.stream(run, tmp_path, "monitor.jsonl", follow=False)
    assert run.logged == [{"train/step": 5, "train/loss": 1.0}]


def test_reporting_interval_keeps_evaluation_and_final_step(tmp_path):
    history = tmp_path / "train.jsonl"
    history.write_text("".join(json.dumps({"step": i}) + "\n" for i in range(1, 26)))
    (tmp_path / "monitor.jsonl").write_text('{"step": 17}\n')
    run = Recorder()
    for _ in range(2):  # Resume from the uploaded summary without duplicate steps.
        wandb_metrics.stream(run, tmp_path, history.name, follow=False, every=10, final=25)
    assert run.logged == [{"train/step": 10}, {"train/step": 20}, {"train/step": 25}, {"eval/step": 17}]


def test_fit_wandb_opt_in_and_resume(tmp_path):
    # Stub only the SDK. The real follower runs in a child process.
    (tmp_path / "wandb.py").write_text("""
import json, os
from pathlib import Path
out = Path(os.environ["TEST_EVENTS"])
def emit(obj):
    with out.open("a") as stream:
        print(json.dumps(obj), file=stream)
def Settings(**kw):
    return kw
class Run:
    summary = {}
    url = dir = "test"
    def __enter__(self): return self
    def __exit__(self, *args): emit({"finished": True})
    def define_metric(self, *args, **kwargs): pass
    def log(self, values): emit(values)
def init(**kwargs):
    emit(kwargs)
    return Run()
""")
    cfg = yaml.safe_load((ROOT / "configs/s4-adaptive-ess-5k.yaml").read_text())
    cfg["training"].update(steps=3, width=8, depth=1, batch=8, replay=2, ess_gamma=.5,
                           log_every=1, progress_every=2)
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(cfg))
    output = tmp_path / "events.jsonl"
    env = dict(os.environ, WANDB_MODE="offline", WANDB_PROJECT="test-project",
               TEST_EVENTS=str(output), PYTHONPATH=str(tmp_path))
    cmd = [sys.executable, "-B", "fit.py", "--config", str(path), "--test-dir", str(tmp_path/"fit")]

    def launch(*args):
        subprocess.run(cmd + list(args), cwd=ROOT, env=env, check=True, timeout=120)

    launch("--stop", "1")
    assert not output.exists()
    launch("--wandb", "--dry-run")
    assert not output.exists()
    launch("--wandb")
    init, first, second, done = map(json.loads, output.read_text().splitlines())
    assert init["project"] == "test-project" and init["config"]["seed"] == 17
    assert "data" not in init["config"] and "out" not in init["config"]
    assert init["settings"]["x_disable_stats"] and init["settings"]["disable_code"]
    assert not init["settings"]["x_save_requirements"]
    assert (first["train/step"], second["train/step"]) == (2, 3)
    assert {"train/conditional_kl", "train/ess_loss", "train/ess_beta", "train/ess_tempered"} <= second.keys()
    assert second["train/ess_tempered"] >= .5 * second["train/fresh"]
    assert done == {"finished": True}
