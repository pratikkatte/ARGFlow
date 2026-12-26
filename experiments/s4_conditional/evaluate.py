"""Fresh S4 CPU draws from one frozen policy, with independent bank keys.

Run from the project root with python -m experiments.s4_conditional.evaluate
CHECKPOINT --out PREFIX. Use the same master, batch size and training seed for
paired fits. Keys match at the batch level, not at each variable-length jump.
"""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from biology import project
from configuration import ROOT
from environment import read_data
from evaluation.run import validate_inputs
from importance import log_weights
from training import network, read_checkpoint
from training.metrics import weight_summary, weight_text
from training.paths import rescore, rollout


def mean_times(projections, weights):
    """Integrate constant TMRCA spans once per boundary, not once per draw per bp."""
    first = projections[0]
    change = np.zeros((first.length + 1, first.tm.shape[1]))
    for p, w in zip(projections, weights, strict=True):
        scaled = p.tm * w
        change[p.cuts[:-1]] += scaled
        change[p.cuts[1:]] -= scaled
    return change[:-1].cumsum(axis=0)


def summarize(logw, decisions, recombinations, projections, truth):
    weights, metrics = weight_summary(logw)
    metrics.update(mean_log_weight=float(logw.mean()), longest=int(decisions.max()))
    means = {}
    for name, w in [('direct', np.full(len(weights), 1 / len(weights))), ('snis', weights)]:
        mean = mean_times(projections, w)
        means[name + '_tmrca'] = mean
        metrics[name + '_tmrca_rmse'] = float(np.sqrt(np.mean((mean - truth)**2)))
        metrics[name + '_mean_recombinations'] = float(w @ recombinations)
        metrics[name + '_mean_decisions'] = float(w @ decisions)
    return metrics, means


@torch.inference_mode()
def evaluate(checkpoint, out, banks, draws, batch, master, reference=None):
    saved = read_checkpoint(checkpoint)
    cfg = saved['config']
    data = ROOT / 'data/S4/test.jsonl'
    obs, = read_data(data)
    if read_data(ROOT / cfg['data']) != [obs]:
        raise ValueError('Checkpoint must use the frozen S4 observation')
    panel, actual = validate_inputs(data, data.parent / 'truth' / data.name)
    truth = mean_times([project(panel, actual['events'])], [1.])
    if reference is not None:
        with np.load(reference) as archive:
            target = archive['snis_tmrca'][-1]
        if target.shape != truth.shape or not np.isfinite(target).all():
            raise ValueError('Reference must contain pooled S4 pairwise TMRCA means')
    model = network(cfg)
    model.load_state_dict(saved['model'])
    model.eval()
    meta = dict(seed=cfg['seed'], variant=cfg['variant'], step=saved['step'],
                master=master, batch=batch)
    logw = np.empty((banks, draws))
    decisions = np.empty((banks, draws), dtype=np.int64)
    counts = np.empty_like(decisions)
    projections, rows = [], []
    arrays = dict(direct_tmrca=[], snis_tmrca=[])
    errors = []

    def record(bank, lw, sizes, recomb, projected, error):
        metrics, means = summarize(lw, sizes, recomb, projected, truth)
        if reference is not None:
            for name, mean in means.items():
                metrics[name + '_reference_rmse'] = float(np.sqrt(np.mean((mean - target)**2)))
        rows.append(dict(**meta, bank=bank, **metrics, rescore_error=error))
        for name, value in means.items():
            arrays[name].append(value)
        print(f"{cfg['variant']} seed {cfg['seed']} bank {bank}  {weight_text(metrics)}", flush=True)

    for bank in range(banks):
        paths = []
        for start in range(0, draws, batch):
            key = np.random.SeedSequence([master, cfg['seed'], bank, start], spawn_key=(17,))
            actions, clocks = (np.random.default_rng(k) for k in key.spawn(2))
            fresh = rollout(model, [obs] * min(batch, draws-start), actions, cfg['cap'])
            projections.extend(project(panel, p.timed(clocks)) for p in fresh)
            paths.extend(fresh)
        logw[bank] = log_weights(paths)
        decisions[bank] = [p.size for p in paths]
        counts[bank] = [p.count for p in paths]
        # Independently reconstruct the menu columns and widths of the first
        # and highest-weight histories, including individual breakpoint links.
        idx = np.unique([0, logw[bank].argmax()])
        q, k, *_ = rescore(model, [paths[i] for i in idx], chunk=cfg['chunk'])
        error = float(np.max(np.abs((k-q).sum(1).numpy() - logw[bank, idx])))
        if not np.isfinite(error) or error > 1e-4:
            raise ArithmeticError(f'Bank {bank} replay mismatch {error}')
        errors.append(error)
        record(bank, logw[bank], decisions[bank], counts[bank], projections[-draws:], error)

    # Pool the unnormalized log weights across all draws, including for SNIS.
    record('pooled', logw.ravel(), decisions.ravel(), counts.ravel(), projections, max(errors))
    out.parent.mkdir(parents=True, exist_ok=True)
    # The first dimension of the TMRCA means follows the CSV, pooled row last.
    np.savez_compressed(str(out)+'.npz', **arrays, truth_tmrca=truth,
                        pairs=list(combinations(range(obs.n), 2)), logw=logw,
                        decisions=decisions, recombinations=counts)
    with Path(str(out)+'.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='Output prefix for CSV and NPZ')
    parser.add_argument('--banks', type=int, default=4)
    parser.add_argument('--draws', type=int, default=1024, help='Fresh draws per bank')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--master', type=int, default=421731)
    parser.add_argument('--reference', type=Path, help='Optional archived S4 TMRCA NPZ, pooled last')
    args = parser.parse_args()
    if min(args.banks, args.draws, args.batch) < 1 or args.master < 0:
        parser.error('Use positive banks, draws and batch and a nonnegative master')
    torch.set_num_threads(1)
    evaluate(**vars(args))
