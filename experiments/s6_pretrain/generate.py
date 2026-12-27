"""Generate S6-r1 supervision on the training host without importing PyTorch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from environment import Action, Observation, State
from simulation.hudson import simulate

TARGET_SEED = 90326
TRAIN_SEED = 31001
VALID_SEED = 31002
MODEL_SEED = 31003
# Only the r1 setting of simulation.generate.LADDER['S6'].
S6 = dict(n=10, length=25000, ne=10000., mu=1e-8, r=1e-8)
MANIFEST = "s6-pretrain-manifest.json"


def _spec():
    if len({TARGET_SEED, TRAIN_SEED, VALID_SEED}) != 3:
        raise ValueError("Simulation seeds must be disjoint")
    return dict(format="s6-ordered-v1", simulator=S6, excluded_seed=TARGET_SEED,
                train_seed=TRAIN_SEED, valid_seed=VALID_SEED)


def _name(split, index):
    seed = {"train": TRAIN_SEED, "valid": VALID_SEED}[split]
    return f"S6-{seed}-r1-{split}-{index:06d}"


def example(split, index):
    """One ordered history under the same integrated Hudson model used by the target."""
    seed = {"train": TRAIN_SEED, "valid": VALID_SEED}[split]
    if seed == TARGET_SEED or TRAIN_SEED == VALID_SEED:
        raise ValueError("Simulation seeds must be disjoint")
    data_key, order_key = np.random.SeedSequence([seed, 6, index]).spawn(2)
    panel, history = simulate(_name(split, index), rng=np.random.default_rng(data_key), **S6)
    order = np.random.default_rng(order_key)
    actions = []
    for event in history["events"]:
        # Conditional on the unordered Poisson overlay, all within-interval
        # mutation orders are equiprobable. Preserve every exact physical event.
        sites = list(event["mutations"])
        order.shuffle(sites)
        actions.extend(Action("M", site) for site in sites)
        actions.append(Action(event["kind"], event["i"], event["j"]))
    return Observation(**panel), tuple(actions)


def _encode(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _record(key):
    obs, actions = example(*key)
    # Check legality once during parallel generation, before publishing either split.
    state = State.initial(obs, snp_bins=True)
    for action in actions:
        state = state.step(action)
    if not state.terminal:
        raise ValueError(f"Incomplete trajectory for {obs.name}")
    return _encode(dict(panel=obs.to_dict(), actions=[(a.kind, a.i, a.j) for a in actions]))


def _write(root, split, count, pool):
    keys = ((split, i) for i in range(count))
    rows = pool.map(_record, keys, chunksize=8) if pool else map(_record, keys)
    digest = hashlib.sha256()
    with (root / f"s6-pretrain-{split}.jsonl").open("xb") as out:
        for line in rows:
            out.write(line)
            digest.update(line)
    return dict(count=count, sha256=digest.hexdigest())


def generate(out, *, train_size=59000, valid_size=5000, workers=1):
    """Publish a new complete dataset. Worker count and scheduling do not affect bytes."""
    if min(train_size, valid_size, workers) < 1:
        raise ValueError("Split sizes and workers must be positive")
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new directory. Already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = _spec()
    with TemporaryDirectory(prefix=".s6-pretrain-", dir=out.parent) as tmp:
        root = Path(tmp) / "dataset"
        root.mkdir()
        pool = None
        if workers > 1:
            pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        try:
            manifest["train"] = _write(root, "train", train_size, pool)
            manifest["valid"] = _write(root, "valid", valid_size, pool)
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
        payload = _encode(manifest)
        (root / MANIFEST).write_bytes(payload)
        root.rename(out)
    return hashlib.sha256(payload).hexdigest()


def _load_split(root, split, spec):
    if type(spec.get("count")) is not int or spec["count"] < 1:
        raise ValueError(f"Invalid {split} count")
    digest = hashlib.sha256()
    rows = []
    with (root / f"s6-pretrain-{split}.jsonl").open("rb") as stream:
        for i, line in enumerate(stream):
            digest.update(line)
            row = json.loads(line)
            obs = Observation(**row["panel"])
            if obs.name != _name(split, i) or any(getattr(obs, k) != v for k, v in S6.items()):
                raise ValueError(f"Unexpected S6 panel in {split} at row {i}")
            rows.append((obs, tuple(Action(kind, a, b) for kind, a, b in row["actions"])))
    if len(rows) != spec["count"] or digest.hexdigest() != spec.get("sha256"):
        raise ValueError(f"Invalid {split} count or checksum")
    return rows


def load_dataset(path):
    """Check the S6 settings, ordered splits and file hashes before training."""
    root = Path(path)
    payload = (root / MANIFEST).read_bytes()
    manifest = json.loads(payload)
    spec = _spec()
    if (set(manifest) != set(spec) | {"train", "valid"} or
            any(manifest[key] != value for key, value in spec.items())):
        raise ValueError("Incompatible S6 dataset format, simulator or seeds")
    train = _load_split(root, "train", manifest["train"])
    valid = _load_split(root, "valid", manifest["valid"])
    return train, valid, hashlib.sha256(payload).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New directory, e.g. results/s6-sim")
    parser.add_argument("--train-size", type=int, default=59000)
    parser.add_argument("--valid-size", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    digest = generate(**vars(args))
    print(f"Wrote {args.train_size} training and {args.valid_size} validation histories to {args.out}")
    print(f"Dataset SHA256 {digest}")
