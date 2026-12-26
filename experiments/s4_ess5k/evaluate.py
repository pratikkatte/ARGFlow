"""Evaluate a frozen S4 model on new CPU draws and a common posterior reference.

From the repository root, run `python -m experiments.s4_ess5k.evaluate CHECKPOINT`
once per fit. Different fits can run concurrently, each with one CPU thread.
Use --masters to add independent streams. Matching completed streams are reused.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from configuration import ROOT, load_config
from environment import Observation, read_data
from experiments.s4_conditional import reference_eval as ref
from experiments.s4_conditional.evaluate import evaluate
from training import read_checkpoint

RUN = (ROOT / 'results/runs/s4-ess-5k-b8').resolve()
REPORTS = RUN / 'adaptive-ess-reports'
ARMS = ('subtb', 'conditional', 'ess', 'prefix', 'adaptive-ess')
MASTERS = (552703, 938117, 713269, 306143)
BANKS, DRAWS, BATCH, STEP = 8, 1024, 8, 5000


def adaptive_gamma():
    """Use the same adaptive target for diagnostics on every frozen policy."""
    return load_config(ROOT / 'configs/s4-adaptive-ess-5k.yaml')['training']['ess_gamma']


def validate_masters(masters):
    if not masters or len(set(masters)) != len(masters) or min(masters) < 0:
        raise ValueError('Choose distinct nonnegative evaluation master keys')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_scores(checkpoint):
    """Use the same 4,320 stratified posterior selections as the 2k study."""
    target = json.loads((ref.OUT / 'reference.json').read_text())
    obs, = read_data(ROOT / ref.PANEL)
    if Observation.from_dict(target['panel']) != obs:
        raise ValueError('Cached reference does not match S4')
    paths, weights, reps = ref.reference_paths(obs)
    labels = target['labels']
    first = np.array(target['first'])
    first /= first.sum()
    np.testing.assert_allclose(np.bincount(reps, weights)[2:], first.sum(1), rtol=1e-10)
    actual = first.sum(0)
    _, pred, logq = ref.score(checkpoint, obs, labels, paths)
    log_ratio = np.array([p.log_reward for p in paths]) - logq - target['log_z']
    recomb = np.array([group.startswith('R') for group in labels])
    summary = dict(forward_kl_nats=float(weights @ log_ratio),
                   ref_under_10x=float(weights[log_ratio > np.log(10)].sum()),
                   first_action_tv=float(np.abs(pred - actual).sum()/2),
                   first_recomb=float(pred[recomb].sum()),
                   first_recomb_error=float(abs((pred-actual)[recomb].sum())))
    groups = [dict(group=label, target=float(p), policy=float(q))
              for label, p, q in zip(labels, actual, pred, strict=True)]
    return dict(metrics=summary, groups=groups)


def evaluate_fit(checkpoint, masters):
    validate_masters(masters)
    saved = read_checkpoint(checkpoint)
    cfg = saved['config']
    if (saved['step'], cfg['batch'], cfg['device']) != (STEP, BATCH, 'cpu'):
        raise ValueError('Expected a 5,000-step S4 CPU fit with batch size 8')
    seed, arm = cfg['seed'], cfg['variant']
    if checkpoint.resolve() != RUN/'train'/str(seed)/arm/f'step{STEP:06d}.pt':
        raise ValueError('Pass the final snapshot from the s4-ess-5k-b8 run')
    out = RUN/'eval'/str(seed)/arm
    out.mkdir(parents=True, exist_ok=True)
    identity = digest(checkpoint)
    scores = out/'reference.json'
    if not scores.exists() or json.loads(scores.read_text())['checkpoint'] != identity:
        report = reference_scores(checkpoint)
        scores.write_text(json.dumps(dict(checkpoint=identity, **report), indent=2) + '\n')
        print(f"{seed} {arm} {report['metrics']}", flush=True)
    for master in masters:
        prefix = out/str(master)
        done = prefix.with_suffix('.json')
        manifest = dict(checkpoint=identity, master=master, banks=BANKS, draws=DRAWS, batch=BATCH)
        if (done.exists() and json.loads(done.read_text()) == manifest and
                all(prefix.with_suffix(ext).exists() for ext in ('.npz', '.csv'))):
            print(f'Using completed {seed} {arm} master {master}', flush=True)
            continue
        done.unlink(missing_ok=True)
        print(f'Starting {seed} {arm} master {master}', flush=True)
        evaluate(checkpoint, prefix, BANKS, DRAWS, BATCH, master)
        done.write_text(json.dumps(manifest) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--masters', nargs='+', type=int, default=MASTERS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate_fit(args.checkpoint, args.masters)
