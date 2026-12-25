"""Isolated training process. Never load simulated ancestry or reference labels."""
import os
import sys
import fcntl
import hashlib
import json
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
from configuration import ROOT, PLAN, TRAIN_DIR, VARIANT, check_training_sources, training_settings


def restrict_data(root):
    data = Path('data').resolve()
    allowed = (data/'S4/test.jsonl').resolve()
    launch = root.parent / (root.name + ".inputs.json")
    allowed_metadata = {launch.resolve(), launch.with_suffix(".json.tmp").resolve()}
    def guard(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if p in allowed_metadata: return
        if ('truth' in p.parts or 'diagnostics' in p.parts or 'argflow_e5_1' in p.parts
            or 'argflow_e5_4' in p.parts or 'argflow_e5_3' in p.parts or 'argflow_e5_2' in p.parts or 'argflow_e5_5000' in p.parts or (Path('results').absolute() in p.parents and root.absolute() not in p.parents)
            or (data in p.parents and p != allowed)):
            raise PermissionError(f'Forbidden training input {p}')
    sys.addaudithook(guard)


def write_manifest(path, manifest):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(path)


def validate_resume(root, launch, stamp, sources, expected, stop):
    """Check the original run before writing any files, even after an interruption."""
    from training import read_checkpoint

    manifests = [json.loads(p.read_text()) for p in (launch, stamp) if p.is_file()]
    if not manifests or any(m != manifests[0] for m in manifests):
        raise ValueError(f"Missing or conflicting training manifests for {root}")
    original = manifests[0]
    if set(original) != set(sources):
        raise ValueError(f"Training source list changed for {root}: {sorted(set(original) ^ set(sources))}")
    check_training_sources(original)
    saved = read_checkpoint(root / "latest.pt")
    recorded = json.loads((root / "config.json").read_text())
    if saved["config"] != recorded:
        raise ValueError(f"Checkpoint and config.json disagree in {root}")
    step = saved["step"]
    if step != len(saved["history"]) or step > stop:
        raise ValueError(f"Checkpoint step {step} is inconsistent with its history or requested stop {stop}")
    changes = [f"{key}: {recorded.get(key)!r} -> {value!r}"
               for key, value in expected.items() if key not in recorded or recorded[key] != value]
    if changes:
        raise ValueError(
            f"Training settings differ from {root}/latest.pt at step {step}: " + ", ".join(changes)
            + ". Restore the saved values to resume or set ARGFLOW_RUN to a new name for a separate run."
        )
    return original, step


def fit(root,arm,seed,stop,device):
    import torch
    import time
    from training.engine import train,configure
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings=training_settings(seed,device=device,out=root)
    expected=configure(settings)
    cuda = settings['device']=='cuda'
    if cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Check the GPU allocation and PyTorch build.')
    # Some CUDA builds have no deterministic floating-point cumsum for SubTB.
    # Prefer deterministic kernels and surface any CUDA exceptions as warnings.
    torch.use_deterministic_algorithms(True, warn_only=cuda)
    print('Training on',torch.cuda.get_device_name(0) if cuda else 'CPU', 'with PyTorch', torch.__version__, flush=True)
    sources={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
             for name in ['fit.py','training/engine.py','training/paths.py','training/replay.py',
                          'training/__init__.py','policy/__init__.py','policy/features.py','environment/__init__.py',
                          'likelihood/history.py','gfn/interventions.py','gfn/objectives.py','configuration.py',
                          'config.yaml',settings['data']]}
    stamp=root/'sources.json'
    launch=root.parent/(arm+'.inputs.json')
    if settings['data']!='data/S4/test.jsonl': raise ValueError('Observation file changed')
    path=root/'latest.pt'
    if not 0<stop<=settings['steps']: raise ValueError('Bad stopping update')
    resume=path.exists()
    if resume:
        sources,step=validate_resume(root,launch,stamp,sources,expected,stop)
        if not launch.exists():
            write_manifest(launch,sources)
        print(f"Resuming {path} at update {step} of {settings['steps']}",flush=True)
    elif root.exists():
        raise RuntimeError(f"Found {root} without latest.pt. Preserving the directory. "
                           "Set ARGFLOW_RUN to a new name for a separate run.")
    else:
        # A failed launch may have written only its input file. There is no
        # output directory or checkpoint to resume in this case.
        write_manifest(launch,sources)
    if (root/'failure.json').exists():
        (root/'failure.json').rename(root/f'failure_{time.time_ns()}.json')
    try:
        _,history=train({} if resume else settings,resume=path if resume else None,stop=stop)
    except BaseException as exc:
        if root.is_dir() and not (root/'failure.json').exists():
            (root/'failure.json').write_text(json.dumps(dict(reason=repr(exc))))
        raise
    if not stamp.exists():
        write_manifest(stamp,sources)
    print(f"{len(history)} updates, {history[-1]['seconds']:.2f}s training, "
          f"{history[-1]['updates_per_s']:.3f} updates/s, peak RSS {history[-1]['peak_mib']:.1f} MiB")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train the shared SubTB policy from config.yaml")
    seeds = PLAN["seeds"]
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, choices=seeds, help="Default to the first configured seed")
    choice.add_argument("--seed-index", type=int, choices=range(len(seeds)), help="Zero-based Slurm task index")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override config.yaml for this fit")
    parser.add_argument("--stop", type=int, default=PLAN["updates"], help="Pause at this step, keeping the full LR schedule")
    parser.add_argument("--test-dir", type=Path, help="Separate training directory for short test runs")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved settings without training")
    args = parser.parse_args()
    os.chdir(ROOT)
    seed = args.seed if args.seed is not None else seeds[args.seed_index or 0]
    if not 1 <= args.stop <= PLAN["updates"]:
        parser.error("--stop must be between 1 and the configured number of updates")
    root = (args.test_dir or TRAIN_DIR) / str(seed) / VARIANT
    if args.dry_run:
        from training import network
        from training.engine import configure
        cfg = configure(training_settings(seed, device=args.device, out=root))
        cfg["parameters"] = sum(p.numel() for p in network(cfg).parameters())
        print(json.dumps(cfg, indent=2))
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / (VARIANT + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        restrict_data(root)
        fit(root, VARIANT, seed, args.stop, args.device)


if __name__ == "__main__":
    main()
