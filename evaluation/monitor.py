"""Score one frozen checkpoint in a separate process, independent of training."""
import argparse
import json
from pathlib import Path

from configuration import ROOT, prefer_conda_packages, wide_shape

if __name__ == "__main__":
    prefer_conda_packages()

import numpy as np
import torch

import biology
from environment import read_data
from evaluation.calibration import LEVELS
from evaluation.run import validate_inputs
from evaluation.uncertainty import _blocks
from importance import log_weights
from training import network, read_checkpoint
from training.metrics import progress_line, weight_summary, weight_text
from training.paths import rollout
from training.tensor_rollout import make_runner


def tmrca_metrics(truth, draws, weights):
    """Pairwise TMRCA RMSE and equal-tailed coverage, weighted by genomic span."""
    methods = ("direct", "snis")
    fields = ["tmrca_rmse", *(f"coverage_{round(100 * level)}" for level in LEVELS)]
    if truth is None:
        return {f"{method}_{field}": None for method in methods for field in fields}

    mass = np.column_stack((np.full(len(draws), 1 / len(draws)), weights))
    alpha = (1 - np.asarray(LEVELS)) / 2
    error = np.zeros(2)
    covered = np.zeros((2, len(LEVELS)))
    for widths, times in _blocks([truth, *draws]):
        actual, samples = times[:, :1], times[:, 1:]
        residual = samples @ mass - actual
        error += widths @ np.square(residual)
        # Test inclusive endpoints without sorting. For left-inverse quantiles,
        # Q(a) <= t <= Q(1-a) iff F(t) >= a and F(t-) < 1-a, including ties.
        below = (samples < actual) @ mass
        through = (samples <= actual) @ mass
        inside = ((through[:, :, None] >= alpha - 1e-13) &
                  (below[:, :, None] < 1 - alpha - 1e-13))
        covered += np.sum(widths[:, None, None] * inside, axis=0)

    total = truth.length * truth.tm.shape[1]
    values = np.column_stack((np.sqrt(error / total), covered / total))
    return {f"{method}_{field}": float(value) for method, row in zip(methods, values)
            for field, value in zip(fields, row)}


def tmrca_rmse(truth, draws, weights):
    """Return the direct and SNIS errors for callers that only need RMSE."""
    scores = tmrca_metrics(truth, draws, weights)
    return [scores["direct_tmrca_rmse"], scores["snis_tmrca_rmse"]]


@torch.no_grad()
def evaluate(checkpoint, draws, batch, master):
    saved = read_checkpoint(checkpoint)
    cfg, step = saved["config"], saved["step"]
    seed = cfg["seed"]
    data = ROOT / cfg["data"]
    observations = read_data(data)
    if len(observations) != 1:
        raise ValueError("Checkpoint evaluation requires a single observation")
    obs, = observations
    model = network(cfg)
    model.load_state_dict(saved["model"])
    model.to(cfg["device"]).eval().requires_grad_(False)
    runner = make_runner(model, observations, batch, "auto", wide_shape=wide_shape(cfg))

    # A separate spawn branch keeps monitoring independent of final bank keys.
    streams = np.random.SeedSequence([master, seed, step], spawn_key=(3,))
    links, times, actions = streams.spawn(3)
    path_rng = np.random.default_rng(links)
    time_rng = np.random.default_rng(times)
    torch.manual_seed(int(actions.generate_state(1, dtype=np.uint64)[0]))
    truth_file = data.parent / "truth" / data.name
    panel = obs.to_dict()
    timed = truth_file.is_file()
    logw = np.empty(draws)
    projections = []
    for start in range(0, draws, batch):
        count = min(batch, draws - start)
        clocks = []
        paths = rollout(model, [obs] * count, path_rng, cfg["cap"], runner=runner,
                        clock_rates=clocks if timed else None)
        logw[start:start + count] = log_weights(paths)
        if timed:
            # Sparse rollouts (including CUDA overflow continuations) return
            # no clock vector. Reconstruct their exact rates as in sample.py.
            if clocks:
                events = (p.timed_from_rates(time_rng, r) for p, r in zip(paths, clocks, strict=True))
            else:
                events = (p.timed(time_rng) for p in paths)
            projections.extend(biology.project(panel, e) for e in events)

    weights, metrics = weight_summary(logw)
    truth = None
    if timed:
        _, actual = validate_inputs(data, truth_file)
        truth = biology.project(panel, actual["events"])
    return dict(seed=seed, step=step, master=master, batch=batch, **metrics,
                **tmrca_metrics(truth, projections, weights))


def record(path, row):
    """Atomically replace a repeated step, ignoring only an incomplete tail."""
    rows = {}
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    previous = json.loads(line)
                    rows[previous["step"]] = previous
    rows[row["step"]] = row
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as stream:
        for step in sorted(rows):
            print(json.dumps(rows[step], allow_nan=False), file=stream)
    tmp.replace(path)


def format_metrics(row):
    rmse = "n/a"
    if row["direct_tmrca_rmse"] is not None:
        rmse = f"direct {row['direct_tmrca_rmse']:.4f}, SNIS {row['snis_tmrca_rmse']:.4f}"
    coverage = []
    for method, label in (("direct", "direct"), ("snis", "SNIS")):
        scores = []
        for level in LEVELS:
            value = row.get(f"{method}_coverage_{round(100 * level)}")
            if value is not None:
                scores.append(f"{level:.0%}={value:.1%}")
        coverage.append(f"{label} coverage " + ("  ".join(scores) or "n/a"))
    return progress_line(f"eval seed {row['seed']}  step {row['step']}  TMRCA RMSE {rmse}",
                         *coverage, weight_text(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--draws", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--master", type=int, default=561210)
    args = parser.parse_args()
    if min(args.draws, args.batch) < 1 or args.master < 0:
        parser.error("draws and batch must be positive and master nonnegative")
    torch.set_num_threads(1)
    row = evaluate(args.checkpoint, args.draws, args.batch, args.master)
    record(args.checkpoint.parent / "monitor.jsonl", row)
    print(format_metrics(row), flush=True)


if __name__ == "__main__":
    main()
