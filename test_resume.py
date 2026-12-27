"""CLI regression checks for ICML launches saved before GPU evaluation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
import yaml

from configuration import LEGACY_FILES, load_config, training_settings
from training import read_checkpoint


ROOT = Path(__file__).resolve().parent
OLD_LAUNCHER = "45f4e1bc149536bc19cbe1949662b335ece035935b706fc90c086d435dd27234"
LOADERS = {
    "c9306cc": "e09b4ff2fe8c10234bf7204820092ff508b54a0aa95c15c265006be790716b9a",
    "7990f80": "26274140461a0b28500138a17ee9a1a455fe57df7915d88e74cca51f6782f158",
}


def model_dir(work, run=None):
    cfg = load_config(work / "config.yaml")
    cfg["run"] = run
    return work / training_settings(cfg["seeds"][0], config=cfg)["out"]


def launch(work, stop, expect_success=True, run=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ARGFLOW_")}
    if run is not None:
        env["ARGFLOW_RUN"] = run
    result = subprocess.run(
        [sys.executable, "-B", "fit.py", "--seed-index", "0", "--device", "cpu", "--stop", str(stop)],
        cwd=work, env=env, capture_output=True, text=True, timeout=120,
    )
    assert (result.returncode == 0) == expect_success, result.stdout + result.stderr
    return result.stdout + result.stderr


@pytest.fixture(scope="module")
def initial_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("icml")
    for item in (*ROOT.glob("*.py"), ROOT / "config.yaml"):
        shutil.copy2(item, work)
    for name in ("environment", "gfn", "likelihood", "policy", "training"):
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
    (work / "data/S4").mkdir(parents=True)
    shutil.copy2(ROOT / "data/S4/test.jsonl", work / "data/S4")
    cfg = yaml.safe_load((work / "config.yaml").read_text())
    cfg.update(observation="data/S4/test.jsonl", output_dir="outputs", run=None)
    cfg["evaluation"]["monitor_every"] = 0
    cfg["training"].update(batch=8, explore=0, replay=2, capacity=256, snapshot_every=500,
                           steps=5000, decay_steps=None, rollout_backend="auto")
    cfg["training"].pop("clip_mode", None)  # Reproduce the legacy global setting.
    cfg["paths"] = LEGACY_FILES.copy()
    (work / "config.yaml").write_text(yaml.safe_dump(cfg))
    launch(work, 1)
    return work


def update(work, section, **changes):
    path = work / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg[section].update(changes)
    path.write_text(yaml.safe_dump(cfg))


@pytest.mark.parametrize("release,interrupted", [("c9306cc", True), ("7990f80", False)])
def test_evaluation_change_resumes_legacy_fit(initial_run, tmp_path, release, interrupted):
    work = shutil.copytree(initial_run, tmp_path / "run")
    root = model_dir(work)
    inputs = root.with_name(root.name + ".inputs.json")
    stamp = root / "sources.json"
    sources = json.loads(inputs.read_text())
    # Earlier training manifests predate the live importance diagnostics.
    del sources["training/metrics.py"], sources["importance.py"]
    sources["fit.py"] = OLD_LAUNCHER
    sources["configuration.py"] = LOADERS[release]
    sources["training/engine.py"] = "528f4cee19e55bf80a4986280f606a4037ad119fc783a14f4b79c36522e9fca7"
    inputs.write_text(json.dumps(sources, indent=2))
    if interrupted:
        # An interrupted process may have saved latest.pt before sources.json.
        stamp.unlink()
    else:
        stamp.write_bytes(inputs.read_bytes())
    previous = read_checkpoint(root / "latest.pt")
    # Recreate the original checkpoint schema, including the fixed engine fields.
    old = previous["config"]
    assert old.pop("clip_mode") == "global"
    for key in ("min_lr_ratio", "snapshot_every", "probe_every", "files"):
        del old[key]
    old.update(arm="G2", hybrid_flow="shared", curriculum=0, wandb=False,
               flow_penalty=0., policy_penalty=0.)
    (root / "config.json").write_text(json.dumps(old))
    torch.save(previous, root / "latest.pt")
    update(work, "evaluation", device="cpu", draws=256)
    launch(work, 2)
    resumed = read_checkpoint(root / "latest.pt")
    assert resumed["step"] == resumed["scheduler"]["last_epoch"] == 2
    assert resumed["history"][:1] == previous["history"]
    assert resumed["config"] == previous["config"]
    assert json.loads(inputs.read_text()) == json.loads(stamp.read_text()) == sources


@pytest.mark.parametrize("key,value", [("batch", 128), ("clip_mode", "independent")])
def test_changed_training_settings_keep_original_files(initial_run, tmp_path, key, value):
    work = shutil.copytree(initial_run, tmp_path / "run")
    update(work, "training", **{key: value})

    def snapshot():
        return {p: p.read_bytes() for p in model_dir(work).parent.rglob("*") if p.is_file()}

    before = snapshot()
    message = launch(work, 2, expect_success=False)
    # Avoid a false positive from the pytest temporary directory name.
    assert key in message.replace(str(work), "").lower()
    assert snapshot() == before


def test_named_fit_is_separate(initial_run, tmp_path):
    work = shutil.copytree(initial_run, tmp_path / "run")
    original = model_dir(work) / "latest.pt"
    before = original.read_bytes()
    update(work, "training", batch=10)
    launch(work, 1, run="other-batch")
    named = model_dir(work, "other-batch") / "latest.pt"
    saved = read_checkpoint(named)
    assert saved["config"]["batch"] == 10
    assert saved["config"]["out"] == str(named.parent.relative_to(work))
    assert original.read_bytes() == before


def test_orphan_launch_without_model_can_restart(initial_run, tmp_path):
    work = shutil.copytree(initial_run, tmp_path / "run", ignore=shutil.ignore_patterns("outputs"))
    root = model_dir(work)
    inputs = root.with_name(root.name + ".inputs.json")
    inputs.parent.mkdir(parents=True)
    shutil.copy2(model_dir(initial_run).parent / inputs.name, inputs)
    update(work, "training", batch=10)
    launch(work, 1)
    assert read_checkpoint(root / "latest.pt")["config"]["batch"] == 10
    manifest = json.loads(inputs.read_text())
    assert manifest == json.loads((root / "sources.json").read_text())
    assert manifest["config.yaml"] == hashlib.sha256((work / "config.yaml").read_bytes()).hexdigest()
