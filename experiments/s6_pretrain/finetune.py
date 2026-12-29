"""Start a paired S6 fit, using either fresh weights or a supervised policy."""
import argparse
import fcntl
import hashlib
import subprocess
import sys
from contextlib import contextmanager
import json
import time
from pathlib import Path

import torch

from configuration import ROOT, load_config, training_settings
from environment import read_data
from evaluation.monitor import record
from fit import training_sources, write_manifest
from training import read_checkpoint
from training.engine import train
from . import compare
from .supervised import PROFILE, S6, TARGET_SEED, TRAIN_SEED, VALID_SEED


def settings(out, seed, pilot):
    profile = load_config(PROFILE)
    cfg = training_settings(seed, out=out, config=profile)
    # Preserve per-update logs for the scratch and pretrained comparisons.
    cfg.update(conditional_weight=0., log_every=1, progress_every=10)
    target = ROOT / "data/S6/test.jsonl"
    if (ROOT / cfg["data"]).resolve() != target:
        raise ValueError("Expected the original S6 target")
    obs, = read_data(target)
    if obs.name != f"S6-{TARGET_SEED}-r1-test-0000" or any(getattr(obs, k) != v for k,v in S6.items()):
        raise ValueError("Unexpected target seed or simulation parameters")
    if pilot:
        # Match the full profile's replay fraction and warmup.
        cfg.update(device="cpu", rollout_backend="sparse", compact_traces=False,
                   batch=8, replay=2, capacity=256, chunk=512,
                   save_every=10, snapshot_every=25)
    return cfg


@contextmanager
def follow_metrics(out, project, stop):
    if not project:
        yield
        return
    # The follower watches the same advisory lock as fit.py.
    with out.with_name(out.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tracker = subprocess.Popen(
            [sys.executable, "-B", "-u", "wandb_metrics.py", str(out.resolve()),
             "--follow", "--project", project, "--stop", str(stop)],
            cwd=ROOT, stdin=subprocess.DEVNULL)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            try:
                tracker.wait(timeout=60)
            except subprocess.TimeoutExpired:
                tracker.kill()
                tracker.wait()
            if tracker.returncode:
                print("W&B follower failed. Local metrics are available for backfill.", file=sys.stderr)


def run(out, *, initial_policy=None, seed=1, pilot=False, stop=None, resume=False, wandb_project=None):
    cfg = settings(out, seed, pilot)
    if stop is not None and not 1 <= stop <= cfg["steps"]:
        raise ValueError("Stop must be within the configured schedule")
    if not resume and out.exists():
        raise FileExistsError(f"Choose a new directory or use --resume: {out}")
    if resume and initial_policy:
        raise ValueError("Use only --resume for a saved fit")
    gpu = cfg["device"] == "cuda"
    if gpu:
        # Check the runtime and driver before creating any launch files.
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA unavailable with PyTorch {torch.__version__}. "
                               "Check the GPU allocation and CUDA-enabled PyTorch build.")
        print(f"Fine-tuning on {torch.cuda.get_device_name(0)}", flush=True)
    if initial_policy:
        info = read_checkpoint(initial_policy)["pretrain"]
        if (info["simulator"] != S6 or info["excluded_seed"] != TARGET_SEED or
                (info["train_seed"], info["valid_seed"]) != (TRAIN_SEED, VALID_SEED)):
            raise ValueError("Expected a policy trained on the independent S6 splits")
    sources = training_sources(cfg, hashlib.sha256(PROFILE.read_bytes()).hexdigest())
    for name in ("simulation/hudson.py", "experiments/s6_pretrain/generate.py",
                 "experiments/s6_pretrain/supervised.py", "experiments/s6_pretrain/compare.py",
                 "experiments/s6_pretrain/cached.py", "experiments/s6_pretrain/finetune.py"):
        sources[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    manifest = out.with_name(out.name + ".inputs.json")
    latest, previous = None, 0
    if resume:
        latest = out / cfg["files"]["latest"]
        saved = read_checkpoint(latest)
        if json.loads(manifest.read_text()) != sources or any(
                saved["config"].get(k) != v for k,v in cfg.items()):
            raise ValueError("Fit inputs have changed. Restore the original code and settings "
                             "or choose a new output directory.")
        previous = saved["step"]
        del saved
        if stop is not None and stop < previous:
            raise ValueError("Cannot rewind a saved fit")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        if manifest.exists():
            raise FileExistsError(manifest)
        write_manifest(manifest, sources)

    evaluation = load_config(PROFILE)["evaluation"]

    def monitor(checkpoint):
        # compare.evaluate isolates the RNG and never reads a simulated genealogy.
        row = compare.evaluate(checkpoint, draws=evaluation["draws"], batch=evaluation["batch"],
                               master=evaluation["master"])
        record(out / "monitor.jsonl", row)
        print(f"eval step {row['step']}  ESS {row['ess']:.2f}/{row['n']}  "
              f"max weight {row['max_weight']:.2%}", flush=True)

    start = time.perf_counter()
    with follow_metrics(out, wandb_project, stop or cfg["steps"]):
        train({} if resume else cfg, initial_policy=initial_policy, resume=latest, stop=stop,
              monitor_every=0 if pilot else evaluation["monitor_every"], on_monitor=monitor)
    if gpu:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    end = cfg["steps"] if stop is None else stop
    if end > previous:
        # End-to-end throughput includes compilation, evaluation and checkpoint I/O.
        row = dict(step=end, start_step=previous, wall_seconds=elapsed,
                   updates_per_second=(end-previous)/elapsed)
        if gpu:
            row.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        record(out / "performance.jsonl", row)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--initial-policy", type=Path, help="Omit for the from-scratch arm")
    parser.add_argument("--wandb-project", help="Mirror training and evaluation metrics to W&B")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--pilot", action="store_true", help="Use the smaller CPU batch and replay settings")
    parser.add_argument("--stop", type=int, help="Pause without shortening the 5,000-step LR schedule")
    parser.add_argument("--resume", action="store_true")
    run(**vars(parser.parse_args()))
