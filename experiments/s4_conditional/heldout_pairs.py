"""Conditional forward KL on every legal adjacent swap in shared S4 histories.

Run python -m experiments.s4_conditional.heldout_pairs after reference_eval
--prepare. Each occurrence counts once, so the overall mean gives more
weight to histories with more eligible positions. Units are nats per pair.
"""
import argparse
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
import torch

from configuration import ROOT
from environment import State, read_data
from experiments.s4_conditional.reference_eval import HERE, OUT, PANEL, SEEDS, reference_paths, write
from gfn.conditional import swapped_pair
from training import load_policy


def pairs(paths, snp_bins):
    """Reconstruct both orders, checking that the reverse swap recovers the original."""
    for path in paths:
        s = State.initial(path.obs, snp_bins=snp_bins)
        for a, b in pairwise(path.actions):
            mid = s.step(a)
            other = swapped_pair(s, a, b)
            if other:
                c, d = other
                alt = s.step(c)
                left, right = mid.step(b), alt.step(d)
                if (left.pending != right.pending or sorted(left.lineages) != sorted(right.lineages)
                        or swapped_pair(s, c, d) != (a, b)):
                    raise ArithmeticError("Inconsistent swap")
                yield "".join(sorted((a.kind, b.kind))), ((s, a), (mid, b), (s, c), (alt, d))
            s = mid


def score(models, paths):
    """Use independent log-odds calculations for the two-order distribution."""
    stream = pairs(paths, models[0].snp_bins)
    labels, values = [], []
    while batch := list(islice(stream, 192)):
        indices, states, cols, widths, masses = [], {}, [], [], []
        for label, edges in batch:
            labels.append(label)
            for s, a in edges:
                indices.append(states.setdefault(s, len(states)))
                col, width = s.selection(a)
                cols.append(col)
                widths.append(width)
                masses.append(s.rate_of(a) / s.rate)
        # Odds for (original, swapped), using exact link probabilities.
        def odds(x):
            joint = x.reshape(-1, 2, 2).sum(axis=2)
            return joint[:, 0] - joint[:, 1]
        t = odds(np.log(masses))
        p = np.exp(-np.logaddexp(0., -t))
        errors = []
        for net in models:
            logp = net(list(states))[0].numpy()
            v = odds(logp[indices, cols] - np.log(widths))
            errors.append(np.logaddexp(0., v) - np.logaddexp(0., t) + p * (t - v))
        values.append(np.array(errors))
    kl = np.concatenate(values, axis=1)
    if not np.isfinite(kl).all() or np.min(kl) < -1e-10:
        raise ArithmeticError("Invalid conditional KL")
    return np.array(labels), kl


@torch.inference_mode()
def evaluate(checkpoints, draws, master):
    obs, = read_data(ROOT / PANEL)
    paths, weights, _ = reference_paths(obs)
    # A common stratified sample, preserving multiplicities from the archive.
    u = (np.arange(draws) + np.random.default_rng(master).random(draws)) / draws
    heldout = [paths[i] for i in np.searchsorted(weights.cumsum(), u)]
    models, cfgs = zip(*(load_policy(path, "cpu") for path in checkpoints))
    if (any(read_data(ROOT / c["data"]) != [obs] for c in cfgs)
            or len({model.snp_bins for model in models}) != 1):
        raise ValueError("Use S4 checkpoints with the same breakpoint representation")
    labels, kl = score(models, heldout)
    rows = []
    for key in ["all", *np.unique(labels)]:
        mask = np.ones(labels.size, bool) if key == "all" else labels == key
        for ckpt, cfg, mean in zip(checkpoints, cfgs, kl[:, mask].mean(axis=1), strict=True):
            rows.append(dict(seed=cfg["seed"], variant=cfg["variant"], snapshot=ckpt.name,
                             master=master, histories=draws, event_pair=key,
                             pairs=mask.sum(), kl_nats=mean))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "heldout_pairs.csv")
    parser.add_argument("--draws", type=int, default=1024)
    parser.add_argument("--master", type=int, default=92186)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    torch.set_num_threads(1)
    checkpoints = args.checkpoints or [OUT / "train" / str(seed) / variant / "step002000.pt"
                                      for seed in SEEDS for variant in ("subtb", "conditional")]
    rows = evaluate(checkpoints, args.draws, args.master)
    write(args.out, rows)
    for row in rows:
        if row["event_pair"] == "all":
            print(row["seed"], row["variant"], row["pairs"], row["kl_nats"])
