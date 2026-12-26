"""Compare an ICML checkpoint with the finite-state posterior on a small panel."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from biology import project
from environment import State, read_data
from evaluation.run import validate_inputs
from importance import normalize, log_weights
from training import load_policy
from training.paths import rollout

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def score(checkpoint, draws, seed):
    model, config = load_policy(checkpoint, 'cpu')
    path = Path(config['data']).resolve()
    if path.parent != ROOT or path.stem not in ('blocks', 'tree'):
        raise ValueError('Use a checkpoint for the tree or blocks panel')
    obs, = read_data(path)
    x, y = validate_inputs(path, ROOT/'truth'/path.name)
    ref = json.loads((ROOT/(path.stem+'_reference.json')).read_text())
    target = np.asarray(ref['mean_tmrca'])
    truth = project(x, y['events']).tm
    s = State.initial(obs, snp_bins=model.snp_bins)
    law = {tuple(a['action']): a['prob'] for a in ref['first_actions']}
    actual = model([s])[0][0].exp().numpy()
    expected = np.array([law[(a.kind, a.i, a.j)] for a in s.menu])
    tv = float(np.abs(actual-expected).sum()/2)
    rng, times = [np.random.default_rng(k) for k in np.random.SeedSequence(seed).spawn(2)]
    paths = []
    for start in range(0, draws, 32):
        paths.extend(rollout(model, [obs]*min(32, draws-start), rng))
    weights, log_z = normalize(log_weights(paths))
    samples = np.stack([project(x, p.timed(times)).tm for p in paths])
    assert samples.shape[1:] == target.shape == truth.shape
    direct = samples.mean(axis=0)
    snis = np.einsum('i,ijk->jk', weights, samples)

    def rmse(a, b):
        return float(np.sqrt(np.mean((a-b)**2)))

    return dict(panel=obs.name, checkpoint=Path(checkpoint).name, draws=draws, seed=seed,
                first_action_tv=tv, mean_actions=float(np.mean([p.size for p in paths])),
                posterior_mean_actions=ref['mean_actions'], ess_fraction=float(1/(draws*(weights @ weights))),
                estimated_log_z=float(log_z), posterior_log_z=ref['log_z'],
                direct_vs_posterior=rmse(direct, target), snis_vs_posterior=rmse(snis, target),
                direct_vs_truth=rmse(direct, truth), posterior_vs_truth=rmse(target, truth))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, nargs='+')
    parser.add_argument('--draws', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=90326)
    args = parser.parse_args()
    if args.draws <= 0:
        parser.error('Use positive draws')
    torch.set_num_threads(1)
    for checkpoint in args.checkpoint:
        print(json.dumps(score(checkpoint, args.draws, args.seed), allow_nan=False), flush=True)
