"""Backfill or follow one ARGFlow fit's scalar metrics in Weights & Biases."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from configuration import prefer_conda_packages


def training_active(root):
    """The launcher holds this lock through the last checkpoint evaluation."""
    try:
        with root.with_name(root.name + ".lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def metrics(row, prefix):
    """Preserve JSONL scalar names and add the percentages printed on screen."""
    values = {}
    for key, value in row.items():
        if isinstance(value, (int, float)):
            values[f"{prefix}/{key}"] = value
    for name, panel in row.get("by_observation", {}).items():
        # Panel order can change between batches. Keep a stable series per
        # panel without using observation names in uploaded metric keys.
        tag = hashlib.sha256(name.encode()).hexdigest()[:12]
        values.update(metrics(panel, f"{prefix}/panel_{tag}"))
    for key in ("ess_frac", "max_weight", "clip_fraction"):
        if key in row:
            values[f"{prefix}/{key}_pct"] = 100 * row[key]
    if "memory_mb" in row:
        values[f"{prefix}/gpu_peak_allocated_gib"] = row["memory_mb"] / 1024
    return values


def stream(run, root, history, follow, *, every=1, final=None):
    """Track the two histories independently, even when eval arrives late."""
    sources = {"train": root / history}
    if history != "monitor.jsonl":
        sources["eval"] = root / "monitor.jsonl"
    last, observed = {}, {}
    train_offset = 0
    for prefix in sources:
        axis = f"{prefix}/step"
        run.define_metric(axis)
        run.define_metric(f"{prefix}/*", step_metric=axis)
        last[prefix] = run.summary.get(axis, -1)
    while True:
        active = follow and training_active(root)
        for prefix, path in sources.items():
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            # Evaluation atomically replaces its file. Recovery can also
            # truncate training history to the last consistent checkpoint.
            stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            previous = observed.get(prefix)
            if previous == stamp:
                continue
            with path.open("rb") as source:
                if prefix == "train":
                    # Only skip complete rows of an append-only history.
                    if previous and previous[0] == stat.st_ino and previous[1] < stat.st_size:
                        source.seek(train_offset)
                    else:
                        train_offset = 0
                for line in source:
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if prefix == "train":
                        train_offset += len(line)
                        if row["step"] % every and row["step"] != final:
                            continue
                    if row["step"] > last[prefix]:
                        run.log(metrics(row, prefix))
                        last[prefix] = row["step"]
            observed[prefix] = stamp
        if not active:
            return
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="Fit directory containing config.json")
    parser.add_argument("--follow", action="store_true", help="Follow updates while fit.py holds its lock")
    parser.add_argument("--every", type=int, help="Upload training steps divisible by this interval")
    parser.add_argument("--stop", type=int, help="Also upload this fit's final or paused update")
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "ARGFlow"))
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    args = parser.parse_args()
    root = args.fit
    config = root / "config.json"
    # A worker launched alongside fit.py can start before the initial save.
    while args.follow and training_active(root) and not (config.exists() and config.stat().st_size):
        time.sleep(1)
    if not config.is_file():
        parser.error(f"No training configuration at {config}")
    cfg = json.loads(config.read_text())
    every = args.every if args.every is not None else cfg.get("progress_every") or 1
    if every < 1:
        parser.error("--every must be positive")
    history = cfg["files"]["history"]
    if Path(history).name != history:
        parser.error("Expected a history filename within the fit directory")
    prefer_conda_packages()
    try:
        import wandb
    except ImportError:
        parser.error("Install the optional tracker with python -m pip install 'wandb>=0.27,<1'")

    # The immutable fit configuration survives checkpoint recovery. Its
    # location and creation stamp distinguish seeds, test runs and new fits.
    identity = f"{config.resolve()}:{config.stat().st_mtime_ns}"
    run_id = hashlib.sha256(identity.encode()).hexdigest()[:16]
    label = Path(cfg["data"]).parent.name
    if label not in ("S4", "S5", "S6"):
        label = "ARGFlow"
    name = f"{label}-{cfg['variant']}-seed{cfg['seed']}"
    # Do not send dataset paths, saved models, code, or the follower's own
    # system stats. It may be on a different host from the training GPU.
    settings = wandb.Settings(console="off", disable_git=True, disable_code=True,
                              x_disable_stats=True, x_disable_meta=True,
                              x_disable_machine_info=True, x_save_requirements=False)
    params = {k: v for k, v in cfg.items() if isinstance(v, (float, int))}
    params.update({k: cfg[k] for k in ("objective", "device", "variant", "rollout_backend")})
    offline = os.environ.get("WANDB_MODE") in ("offline", "disabled", "dryrun")
    with wandb.init(project=args.project, entity=args.entity, name=name, id=run_id,
                    resume=None if offline else "allow", config=params, settings=settings) as run:
        print(f"W&B metrics for {name} at {run.dir if offline else run.url}", flush=True)
        stream(run, root, history, args.follow, every=every, final=args.stop or cfg["steps"])


if __name__ == "__main__":
    main()
