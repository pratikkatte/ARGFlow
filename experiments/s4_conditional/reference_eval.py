"""S4 checks against independent importance samples, without access to the true ARG.

Build once with `python -m experiments.s4_conditional.reference_eval --prepare`.
Then pass alternating baseline and conditional checkpoints. The archive is only
needed for preparation. CLI paths are relative to the current directory.
"""
import argparse
import csv
import gzip
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import torch

from configuration import ROOT
from environment import Action, Observation, State, read_data
from likelihood.history import Episode
from simulation.hudson import replay
from training import network, read_checkpoint
from training.paths import rescore

PANEL = Path("data/S4/test.jsonl")
SEEDS = (17, 27, 37, 47, 57)
REPS = range(2, 20)
N = 8192
# Only the full path divergence requires resampling, not first moves or times.
PER_BANK = 48
SHIFT = -108.0
OUT = ROOT / "results/runs/s4-pairs-2k-b8"
HERE = Path(__file__).resolve().parent


def group(a):
    return f"C{a.i+1}_{a.j+1}" if a.kind == "C" else f"{a.kind}{a.i+1}"


def write(path, rows):
    with path.open("w", newline="") as fp:
        table = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def read_bank(root, seed, rep):
    path = root / "banks" / f"bank_{rep:02d}.jsonl.gz"
    info = json.loads((root / "banks" / f"bank_{rep:02d}.json").read_text())
    if (info["seed"], info["arm"], info["rep"], info["checked"], info["sha256"]) != (
            seed, "B", rep, N, hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f"Unexpected archive manifest for {path}")
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != N or any(x["draw"] != i or x["logw"] != x["log_reward"] - x["log_q"]
                             for i, x in enumerate(rows)):
        raise ValueError(f"Invalid archive draws for {path}")
    return rows


def prepare(archive, out):
    """Pool using raw importance weights, including unequal bank normalizers."""
    obs, = read_data(ROOT / PANEL)
    if read_data(archive / PANEL) != [obs]:
        raise ValueError("Incorrect S4 archive")
    labels = sorted({group(a) for a in State.initial(obs).menu})
    pairs = list(combinations(range(obs.n), 2))
    affected = {(a, b): [i for i, (u, v) in enumerate(pairs)
                         if ((a >> u) & (b >> v) & 1) or ((a >> v) & (b >> u) & 1)]
                for a in range(1, obs.full) for b in range(1, obs.full) if not a & b}
    out.mkdir(parents=True, exist_ok=True)
    first = np.zeros((len(REPS), len(labels)))
    times = np.zeros((len(REPS), obs.length, len(pairs)))
    paths = []
    audit = []
    for seed in SEEDS:
        root = archive / f"results/eval/{seed}/B"
        for j, rep in enumerate(REPS):
            rows = read_bank(root, seed, rep)
            weights = np.exp(np.array([r["logw"] for r in rows]) - SHIFT)
            mass = weights.sum()
            # Difference arrays: a merger sets TMRCA for all pairs split
            # between its two children over the full span of that merger.
            delta = np.zeros((obs.length + 1, len(pairs)))
            for row, w in zip(rows, weights.tolist(), strict=True):
                e = row["events"][0]
                a = Action("M", e["mutations"][0]) if e["mutations"] else Action(e["kind"], e["i"], e["j"])
                first[j, labels.index(group(a))] += w
                merges, _ = replay(obs.n, obs.length, row["events"])
                for lo, hi, left, right, t in merges:
                    for col in affected[left, right]:
                        delta[lo, col] += t * w
                        delta[hi, col] -= t * w
            tm = delta[:-1].cumsum(axis=0)
            # Compare every pair in every bank to archived SNIS summaries.
            with np.load(root / f"bio/C_{rep}_{N}.npz") as bank:
                expected = bank["tmrca"][np.triu_indices(obs.n, 1)]
                np.testing.assert_allclose(tm.mean(0) / mass, expected, atol=1e-9, rtol=0)
            times[j] += tm
            # Stratified resampling, preserving the total raw weight of each bank.
            rng = np.random.default_rng([12941, seed, rep])
            positions = (np.arange(PER_BANK) + rng.random(PER_BANK)) / PER_BANK
            ids, counts = np.unique(np.searchsorted(weights.cumsum() / mass, positions),
                                    return_counts=True)
            for idx, count in zip(ids, counts, strict=True):
                r = rows[idx]
                actions = []
                for e in r["events"]:
                    actions.extend(("M", i, -1) for i in e["mutations"])
                    actions.append((e["kind"], e["i"], e["j"]))
                if len(actions) != r["jumps"]:
                    raise ValueError("Corrupt archived trajectory")
                paths.append(dict(seed=seed, rep=rep, draw=int(idx), weight=count * mass / PER_BANK,
                                  actions=actions, logq=r["log_q"], logk=r["log_reward"]))
            audit.append(dict(seed=seed, rep=rep, n=N, weight=mass, sumsq=weights @ weights,
                              peak=weights.max(), ess=mass**2 / (weights @ weights)))
        print(f"Checked S4 archive, seed {seed}", flush=True)
    mass = first.sum(axis=1)
    means = np.concatenate((times / mass[:, None, None], times.sum(0, keepdims=True) / mass.sum()))
    np.savez_compressed(out / "reference_tmrca.npz", snis_tmrca=means, mass=mass)
    write(out / "reference_banks.csv", audit)
    with gzip.open(out / "reference_paths.jsonl.gz", "wt") as f:
        for row in paths:
            f.write(json.dumps(row) + "\n")
    total = sum(a["weight"] for a in audit)
    np.testing.assert_allclose(total, mass.sum(), rtol=1e-10)
    summary = dict(n=len(audit)*N, log_z=SHIFT+math.log(total/(len(audit)*N)),
                   ess=total**2 / sum(x["sumsq"] for x in audit),
                   max_weight=max(x["peak"] for x in audit)/total,
                   resampled=len(audit)*PER_BANK)
    print(summary)
    cache = dict(panel=obs.to_dict(), labels=labels, first=first.tolist(), **summary)
    (out / "reference.json").write_text(json.dumps(cache, indent=2) + "\n")
    diagnostics(out)


def diagnostics(out):
    """Disagreement of two disjoint reference halves, each pooled over all seeds."""
    ref = json.loads((out / "reference.json").read_text())
    first = np.array(ref["first"])
    with np.load(out / "reference_tmrca.npz") as archive:
        tm, mass = archive["snis_tmrca"][:-1], archive["mass"]
    halves = np.array_split(np.arange(len(mass)), 2)
    a, b = [first[h].sum(0) / mass[h].sum() for h in halves]
    x, y = [np.average(tm[h], axis=0, weights=mass[h]) for h in halves]
    write(HERE / "reference_diagnostics.csv", [dict(
        n=ref["n"], ess=ref["ess"], max_weight=ref["max_weight"], log_z=ref["log_z"],
        resampled=ref["resampled"], split_half_tv=np.abs(a-b).sum()/2,
        split_half_tmrca_rmse=np.sqrt(np.mean((x-y)**2)))])


def reference_paths(obs, out=OUT):
    """Return weighted ordered trajectories, combining repeated selections."""
    with gzip.open(out / "reference_paths.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    paths = [Episode(obs, tuple(Action(*a) for a in row["actions"]), row["logk"], row["logq"])
             for row in rows]
    w = np.array([row["weight"] for row in rows])
    return paths, w / w.sum(), np.array([row["rep"] for row in rows])


@torch.inference_mode()
def score(path, obs, labels, paths):
    """Use exactly the production policy and path scorer, including bin widths."""
    saved = read_checkpoint(path)
    cfg = saved["config"]
    if read_data(ROOT / cfg["data"]) != [obs]:
        raise ValueError(f"Not an S4 checkpoint: {path}")
    model = network(cfg)
    model.load_state_dict(saved["model"])
    model.eval()
    state = State.initial(obs, model.snp_bins)
    probabilities = model([state])[0][0].exp().tolist()
    first = np.zeros(len(labels))
    for a, prob in zip(state.menu, probabilities, strict=True):
        first[labels.index(group(a))] += prob
    np.testing.assert_allclose(first.sum(), 1., atol=1e-12, rtol=0)
    logq = []
    for offset in range(0, len(paths), 128):
        block = paths[offset:offset+128]
        q, *_ = rescore(model, block, chunk=cfg["chunk"])
        logq.extend(q.sum(1).tolist())
    if not np.isfinite(logq).all():
        raise FloatingPointError(f"Nonfinite path score from {path}")
    info = dict(seed=cfg["seed"], variant=cfg["variant"], step=saved["step"])
    return info, first, np.asarray(logq)


def jackknife_se(values):
    """Descriptive error conditional on the fitted models, by archive bank index."""
    return float(np.std(values, axis=0) * math.sqrt(len(values) - 1))


def compare(checkpoints, out, prefix):
    ref = json.loads((out / "reference.json").read_text())
    obs, = read_data(ROOT / PANEL)
    if Observation.from_dict(ref["panel"]) != obs:
        raise ValueError("Cached reference panel has changed")
    paths, weights, reps = reference_paths(obs, out)
    logk = np.array([p.log_reward for p in paths])
    # Pair and aggregate before taking differences. Include one pooled estimate
    # and 18 leave-one-bank-index-out replicates (same index across all seeds).
    first = np.array(ref["first"])
    mass = first.sum(axis=1)
    np.testing.assert_allclose(np.bincount(reps, weights)[2:], mass/mass.sum(), rtol=1e-10)
    first = np.vstack((first.sum(0), first.sum(0)-first))
    n = ref["n"] * np.r_[1., np.repeat(1 - 1 / len(REPS), len(REPS))]
    log_z = SHIFT + np.log(first.sum(1)/n)
    first /= first.sum(axis=1, keepdims=True)
    factors = np.vstack((weights, weights * (np.array(REPS)[:, None] != reps)))
    factors /= factors.sum(axis=1, keepdims=True)
    rows, first_actions, pairs = [], [], []
    for baseline, conditional in zip(checkpoints[::2], checkpoints[1::2], strict=True):
        paired = []
        for path in (baseline, conditional):
            info, pred, logq = score(path, obs, ref["labels"], paths)
            tv = np.abs(first - pred).sum(1)/2
            kl = factors @ (logk - logq) - log_z
            row = dict(**info, first_action_tv=tv[0], tv_ref_se=jackknife_se(tv[1:]),
                       forward_kl_nats=kl[0], kl_ref_se=jackknife_se(kl[1:]))
            print(row, flush=True)
            rows.append(row)
            paired.append((tv, kl))
            first_actions.extend(dict(**info, group=label, target=p, policy=q)
                                 for label, p, q in zip(ref["labels"], first[0], pred, strict=True))
        if any(rows[-1][k] != rows[-2][k] for k in ("seed", "step")):
            raise ValueError("Compare checkpoints with the same seed and step")
        # Positive gain means lower divergence for the second policy.
        gains = np.subtract(*paired)
        pairs.append(dict(seed=info["seed"], step=info["step"], tv_gain=gains[0, 0],
                          tv_gain_ref_se=jackknife_se(gains[0, 1:]), kl_gain_nats=gains[1, 0],
                          kl_gain_ref_se=jackknife_se(gains[1, 1:])))
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write(prefix.with_suffix(".csv"), rows)
    write(prefix.with_name(prefix.name + "_first.csv"), first_actions)
    write(prefix.with_name(prefix.name + "_pairs.csv"), pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="rebuild reference from raw archive")
    parser.add_argument("--archive", type=Path, default=ROOT.parent / "argflow_e5_4")
    parser.add_argument("--out", type=Path, default=OUT, help="directory for reference cache")
    parser.add_argument("--prefix", type=Path, default=HERE / "reference_eval", help="output CSV prefix")
    parser.add_argument("checkpoints", type=Path, nargs="*", help="paired baseline and candidate fits")
    args = parser.parse_args()
    if len(args.checkpoints) % 2 or (not args.prepare and not args.checkpoints):
        parser.error("Use --prepare and/or pairs of checkpoint paths")
    torch.set_num_threads(1)
    if args.prepare:
        prepare(args.archive, args.out)
    if args.checkpoints:
        compare(args.checkpoints, args.out, args.prefix)


if __name__ == "__main__":
    main()
