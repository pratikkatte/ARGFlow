#!/usr/bin/env python3
"""Train ARGFlow from a YAML file without loading reference labels."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from configuration import (COMPATIBLE_SOURCES, CONFIG, LOG_SETTINGS, ROOT, check_training_sources,
                           parse_config, prefer_conda_packages, training_identity, training_settings)


class TrainingFiles:
    """Limit data and result reads to the observation and the current fit."""

    def __init__(self, config):
        self.observation = Path(config["observation"]).resolve()
        self.data = (ROOT / "data").resolve()
        self.outputs = set()
        self.protect(Path(config["output_dir"]))
        self.root = None
        self.metadata = set()

    def protect(self, directory):
        # A test directory can be the checkout itself, which contains the code.
        directory = directory.resolve()
        if not ROOT.is_relative_to(directory):
            self.outputs.add(directory)

    def select(self, root):
        self.root = root.resolve()
        self.metadata = {root.with_name(root.name + suffix).resolve()
                         for suffix in (".lock", ".inputs.json", ".inputs.json.tmp")}

    def __call__(self, event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path != self.observation and (path in self.metadata or self.root in path.parents):
            return
        if "truth" in path.parts or "diagnostics" in path.parts:
            raise PermissionError(f"Forbidden training input {path}")
        if path == self.observation:
            return
        if self.data in path.parents or self.outputs.intersection(path.parents):
            raise PermissionError(f"Forbidden training input {path}")


def training_sources(settings, config_digest):
    files = ["fit.py", "training/engine.py", "training/paths.py", "training/replay.py",
             "training/metrics.py", "importance.py",
             "training/__init__.py", "policy/__init__.py", "policy/features.py",
             "environment/__init__.py", "environment/batched.py", "training/tensor_rollout.py",
             "policy/batched.py", "policy/dense.py", "likelihood/history.py",
             "gfn/objectives.py", "configuration.py", settings["data"]]
    # Keep the manifest key stable for alternate YAML files and legacy runs.
    if settings.get("objective") == "ConditionalSubTB":
        files.append("gfn/conditional.py")
    if settings.get("ess_gamma"):
        files.extend(("gfn/tempering.py", "gfn/adaptive.py"))
    elif settings.get("ess_weight"):
        files.append("gfn/ess.py")
    if settings.get("snp_bins"):
        files.append("policy/snp.py")
    sources = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files}
    sources["config.yaml"] = config_digest
    return sources


def write_manifest(path, manifest):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(path)


def validate_resume(root, launch, stamp, sources, expected, stop):
    """Check the original run before writing any files, even after an interruption."""
    from training import read_checkpoint
    from training.engine import checkpoint_step

    manifests = [json.loads(p.read_text()) for p in (launch, stamp) if p.is_file()]
    if not manifests or any(m != manifests[0] for m in manifests):
        raise ValueError(f"Missing or conflicting training manifests for {root}")
    original = manifests[0]
    # Older engine versions did not import the weight diagnostics.
    legacy = (original.get("training/engine.py") in COMPATIBLE_SOURCES["training/engine.py"]
              and set(original) == set(sources) - {"training/metrics.py", "importance.py"})
    if set(original) != set(sources) and not legacy:
        raise ValueError(f"Training source list changed for {root}: {sorted(set(original) ^ set(sources))}")
    check_training_sources(original)
    checkpoint = root / expected["files"]["latest"]
    saved = read_checkpoint(checkpoint)
    recorded = json.loads((root / "config.json").read_text())
    if saved["config"] != recorded:
        raise ValueError(f"Checkpoint and config.json disagree in {root}")
    step = checkpoint_step(saved)
    if step > stop:
        raise ValueError(f"Checkpoint step {step} exceeds requested stop {stop}")
    recorded = training_identity(recorded)
    changes = [f"{key}: {recorded.get(key)!r} -> {value!r}"
               for key, value in training_identity(expected).items()
               if key not in recorded or recorded[key] != value]
    if changes:
        raise ValueError(
            f"Training settings differ from {checkpoint} at step {step}: " + ", ".join(changes)
            + ". Restore the saved values to resume or choose a new run name in the YAML."
        )
    return original, step


def monitor_checkpoint(checkpoint, evaluation):
    """Keep scoring, simulated labels and evaluation RNG out of the trainer."""
    command = [sys.executable, "-B", "-m", "evaluation.monitor", str(checkpoint),
               "--draws", str(evaluation["draws"]), "--batch", str(evaluation["batch"]),
               "--master", str(evaluation["master"])]
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode:
        print(f"Evaluation failed for {checkpoint} (exit {result.returncode}). "
              "Continuing training. The checkpoint is available for rescoring.",
              file=sys.stderr, flush=True)


def fit(settings, stop, config_digest, evaluation=None, *, wandb=False):
    from training.engine import train

    root = Path(settings["out"])
    sources = training_sources(settings, config_digest)
    stamp = root / "sources.json"
    launch = root.with_name(root.name + ".inputs.json")
    path = root / settings["files"]["latest"]
    resume = path.exists()
    if resume:
        sources, step = validate_resume(root, launch, stamp, sources, settings, stop)
        if not launch.exists():
            write_manifest(launch, sources)
        if settings["log_every"]:
            print(f"Resuming {path} at update {step} of {settings['steps']}", flush=True)
    elif root.exists():
        raise RuntimeError(f"Found {root} without {path.name}. Preserving the directory. "
                           "Choose a new run name in the YAML for a separate run.")
    else:
        write_manifest(launch, sources)
    failure = root / "failure.json"
    if failure.exists():
        failure.rename(root / f"failure_{time.time_ns()}.json")
    tracker = None
    if wandb:
        # The follower only reads flushed metrics. Keep network calls, W&B
        # imports and checkpoint evaluation outside the training process.
        # The immutable config.json may predate a change to the reporting interval.
        command = [sys.executable, "-B", "-u", "wandb_metrics.py", str(root), "--follow",
                   "--every", str(settings.get("progress_every") or 1), "--stop", str(stop)]
        try:
            tracker = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL)
        except OSError as exc:
            print(f"Cannot start W&B logger ({exc}). Continuing training.", file=sys.stderr)
    try:
        options = {k: settings[k] for k in LOG_SETTINGS} if resume else settings
        train(options, resume=path if resume else None, stop=stop,
              monitor_every=(evaluation or {}).get("monitor_every", 0),
              on_monitor=lambda ck: monitor_checkpoint(ck, evaluation))
    except BaseException as exc:
        if root.is_dir() and not failure.exists():
            failure.write_text(json.dumps(dict(reason=repr(exc))))
        raise
    if not stamp.exists():
        write_manifest(stamp, sources)
    return tracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG, help="YAML file (default: config.yaml beside fit.py)")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, help="Run one of the configured seeds")
    choice.add_argument("--seed-index", type=int, help="Zero-based index into seeds, e.g. a Slurm task index")
    choice.add_argument("--all-seeds", action="store_true", help="Run all configured seeds sequentially")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override the configured training device")
    parser.add_argument("--stop", type=int, help="Pause at this step, keeping the full LR schedule")
    parser.add_argument("--test-dir", type=Path, help="Override the training directory for short test runs")
    parser.add_argument("--wandb", action="store_true", help="Mirror training and evaluation metrics to W&B")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved settings without training")
    args = parser.parse_args()
    try:
        source = args.config.read_bytes()
        config = parse_config(source)
        digest = hashlib.sha256(source).hexdigest()
    except (OSError, ValueError) as exc:
        parser.error(f"{args.config}: {exc}")
    os.chdir(ROOT)
    seeds = config["seeds"]
    if args.seed is not None:
        if args.seed not in seeds:
            parser.error(f"--seed: invalid choice {args.seed}, expected one of {seeds}")
        seeds = [args.seed]
    elif args.seed_index is not None:
        if not 0 <= args.seed_index < len(seeds):
            parser.error(f"--seed-index: invalid choice {args.seed_index}, expected 0 to {len(seeds) - 1}")
        seeds = [seeds[args.seed_index]]
    elif not (args.all_seeds or config["all_seeds"]):
        seeds = seeds[:1]
    training = config["training"]
    if args.wandb and not training["log_every"]:
        parser.error("--wandb requires training.log_every > 0")
    stop = training["steps"] if args.stop is None else args.stop
    if not 1 <= stop <= training["steps"]:
        parser.error("--stop must be between 1 and the configured number of updates")
    if not Path(config["observation"]).is_file():
        parser.error(f"Missing observation file {config['observation']}")

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(training["threads"])
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from training import network

    torch.set_num_threads(training["threads"])
    torch.set_num_interop_threads(training["threads"])
    guard = TrainingFiles(config)
    if args.test_dir is not None:
        guard.protect(args.test_dir)
    sys.addaudithook(guard)
    fits = [training_settings(seed, device=args.device, train_dir=args.test_dir, config=config)
            for seed in seeds]
    if args.dry_run:
        from environment import read_data
        read_data(config["observation"])
        for settings in fits:
            settings["parameters"] = sum(p.numel() for p in network(settings).parameters())
        print(json.dumps(fits[0] if len(fits) == 1 else fits, indent=2))
        return

    cuda = fits[0]["device"] == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable. Loaded PyTorch {torch.__version__} "
                           f"from {torch.__file__}. Check the GPU allocation and driver compatibility.")
    # Some CUDA builds have no deterministic floating-point cumsum for SubTB.
    torch.use_deterministic_algorithms(True, warn_only=cuda)
    if training["log_every"]:
        print("Training on", torch.cuda.get_device_name(0) if cuda else "CPU", flush=True)
    for settings in fits:
        root = Path(settings["out"])
        guard.select(root)
        root.parent.mkdir(parents=True, exist_ok=True)
        with root.with_name(root.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            tracker = fit(settings, stop, digest, config.get("evaluation"), wandb=args.wandb)
        # Unlock first so the follower can flush the last report and exit.
        if tracker is not None:
            try:
                tracker.wait(timeout=60)
            except subprocess.TimeoutExpired:
                tracker.kill()
                tracker.wait()
            if tracker.returncode:
                print(f"W&B logger failed. Metrics are available locally in {root}.", file=sys.stderr)


if __name__ == "__main__":
    prefer_conda_packages()
    main()
