"""CLI regression checks for ICML launches saved before GPU evaluation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from training import read_checkpoint


ROOT = Path(__file__).resolve().parent
SEED_DIR = Path("results/train/17")
OLD_LAUNCHER = "45f4e1bc149536bc19cbe1949662b335ece035935b706fc90c086d435dd27234"
LOADERS = {
    "c9306cc": "e09b4ff2fe8c10234bf7204820092ff508b54a0aa95c15c265006be790716b9a",
    "7990f80": "26274140461a0b28500138a17ee9a1a455fe57df7915d88e74cca51f6782f158",
}


def launch(work, stop, expect_success=True, run=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ARGFLOW_")}
    if run is not None:
        env["ARGFLOW_RUN"] = run
    result = subprocess.run(
        [sys.executable, "-B", "fit.py", "--seed", "17", "--device", "cpu", "--stop", str(stop)],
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
    root = work / SEED_DIR / "B"
    inputs = root.parent / "B.inputs.json"
    stamp = root / "sources.json"
    sources = json.loads(inputs.read_text())
    sources["fit.py"] = OLD_LAUNCHER
    sources["configuration.py"] = LOADERS[release]
    inputs.write_text(json.dumps(sources, indent=2))
    if interrupted:
        # An interrupted process may have saved latest.pt before sources.json.
        stamp.unlink()
    else:
        stamp.write_bytes(inputs.read_bytes())
    previous = read_checkpoint(root / "latest.pt")
    update(work, "evaluation", device="cpu", draws=256)
    launch(work, 2)
    resumed = read_checkpoint(root / "latest.pt")
    assert resumed["step"] == resumed["scheduler"]["last_epoch"] == 2
    assert resumed["history"][:1] == previous["history"]
    assert resumed["config"] == previous["config"]
    assert json.loads(inputs.read_text()) == json.loads(stamp.read_text()) == sources


def test_changed_training_batch_keeps_original_files(initial_run, tmp_path):
    work = shutil.copytree(initial_run, tmp_path / "run")
    update(work, "training", batch=128)

    def snapshot():
        return {p: p.read_bytes() for p in (work / SEED_DIR).rglob("*") if p.is_file()}

    before = snapshot()
    message = launch(work, 2, expect_success=False)
    # Avoid a false positive from the pytest temporary directory name.
    assert "batch" in message.replace(str(work), "").lower()
    assert snapshot() == before


def test_named_fit_is_separate(initial_run, tmp_path):
    work = shutil.copytree(initial_run, tmp_path / "run")
    original = work / SEED_DIR / "B/latest.pt"
    before = original.read_bytes()
    update(work, "training", batch=10)
    launch(work, 1, run="other-batch")
    named = work / "results/runs/other-batch/train/17/B/latest.pt"
    saved = read_checkpoint(named)
    assert saved["config"]["batch"] == 10
    assert saved["config"]["out"] == str(named.parent.relative_to(work))
    assert original.read_bytes() == before


def test_orphan_launch_without_model_can_restart(initial_run, tmp_path):
    work = shutil.copytree(initial_run, tmp_path / "run", ignore=shutil.ignore_patterns("results"))
    inputs = work / SEED_DIR / "B.inputs.json"
    inputs.parent.mkdir(parents=True)
    shutil.copy2(initial_run / SEED_DIR / inputs.name, inputs)
    update(work, "training", batch=10)
    launch(work, 1)
    root = inputs.parent / "B"
    assert read_checkpoint(root / "latest.pt")["config"]["batch"] == 10
    manifest = json.loads(inputs.read_text())
    assert manifest == json.loads((root / "sources.json").read_text())
    assert manifest["config.yaml"] == hashlib.sha256((work / "config.yaml").read_bytes()).hexdigest()
