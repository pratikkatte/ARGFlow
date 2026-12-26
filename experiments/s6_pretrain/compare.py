"""Paired S6 evaluation on fresh paths, with no access to simulated genealogies."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from configuration import ROOT, wide_shape
from environment import read_data
from importance import log_weights
from training import network, read_checkpoint
from training.metrics import weight_summary
from training.paths import rollout
from training.tensor_rollout import make_runner


@torch.no_grad()
def evaluate(checkpoint, *, draws, batch, master):
    """Use the same random streams for both arms at each update and pool before ESS."""
    if draws < 2 or batch < 1 or master < 0:
        raise ValueError("Need at least two draws, positive batch and nonnegative master")
    saved = read_checkpoint(checkpoint)
    cfg, step = saved["config"], saved["step"]
    obs, = read_data(ROOT / "data/S6/test.jsonl")
    device = torch.device(cfg["device"])
    links, actions = np.random.SeedSequence([master, step], spawn_key=(6,)).spawn(2)
    rng = np.random.default_rng(links)
    logw = np.empty(draws)
    lengths = np.empty(draws, dtype=np.int64)
    # Model construction and CUDA sampling should not advance the training RNG.
    with torch.random.fork_rng(devices=None if device.type == "cuda" else []):
        model = network(cfg)
        model.load_state_dict(saved["model"])
        model.to(device).eval()
        runner = make_runner(model, [obs], batch, "auto", wide_shape=wide_shape(cfg))
        if device.type == "cuda":
            torch.manual_seed(int(actions.generate_state(1, dtype=np.uint64)[0]))
        for start in range(0, draws, batch):
            count = min(draws - start, batch)
            paths = rollout(model, [obs] * count, rng, cfg["cap"], runner=runner)
            logw[start:start + count] = log_weights(paths)
            lengths[start:start + count] = [p.size for p in paths]
    _, metrics = weight_summary(logw)
    # E_q log w = log Z - KL(q || posterior), with the same Z for both policies.
    return dict(checkpoint=str(checkpoint), observation=obs.name, seed=cfg.get("seed"),
                mean_logw=float(logw.mean()),
                step=step, master=master, batch=batch, mean_decisions=float(lengths.mean()),
                longest=int(lengths.max()), **metrics)


def pool(banks):
    """Recover the statistics of concatenated raw draws, without averaging bank ESS."""
    keys = ("checkpoint", "observation", "seed", "step")
    if not banks or any(len({b[k] for b in banks}) != 1 for k in keys):
        raise ValueError("Only pool evaluation banks from the same frozen checkpoint")
    masters = [b["master"] for b in banks]
    if len(set(masters)) != len(masters):
        raise ValueError("Repeated evaluation stream")
    n = sum(b["n"] for b in banks)
    # Each bank's raw weight sum is N_b * exp(log Z_b).
    sums = np.array([np.log(b["n"]) + b["log_z"] for b in banks])
    log_total = np.logaddexp.reduce(sums)
    shares = np.exp(sums - log_total)
    ess = 1 / sum(p*p / b["ess"] for p, b in zip(shares, banks))
    mean = sum(b["n"] * b["mean_logw"] for b in banks) / n
    var = sum((b["n"] - 1)*b["logw_var"] + b["n"]*(b["mean_logw"] - mean)**2
              for b in banks) / (n - 1)
    return dict({k: banks[0][k] for k in keys}, masters=masters, n=n,
                ess=float(ess), ess_frac=float(ess/n), mean_logw=mean, logw_var=var,
                max_weight=float(max(p*b["max_weight"] for p,b in zip(shares, banks))),
                log_z=float(log_total-np.log(n)), longest=max(b["longest"] for b in banks),
                mean_decisions=sum(b["mean_decisions"] * b["n"] for b in banks)/n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--draws", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--master", type=int, action="append", help="Repeat for independent banks")
    parser.add_argument("--pool", action="store_true", help="Pool all specified masters per checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for checkpoint in args.checkpoints:
        banks = [evaluate(checkpoint, draws=args.draws, batch=args.batch, master=master)
                 for master in args.master or [63021]]
        for row in [pool(banks)] if args.pool else banks:
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
