"""Frozen CPU evaluation for S6 and small exact controls. Run from the project root."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import biology
from environment import State, read_data
from evaluation.monitor import tmrca_rmse
from importance import log_weights
from training import load_policy, read_checkpoint
from training.metrics import weight_summary
from training.paths import rollout, rescore


@torch.no_grad()
def evaluate(checkpoint, draws, master, batch, disable_guide=False):
    model, cfg = load_policy(checkpoint)
    if disable_guide:
        if not model.snp_bins:
            raise ValueError('Disabling the guide requires a SNP-bin checkpoint')
        # Keep the learned interval coefficients, geometry and split odds fixed.
        model.snp_mix = 0.
    step = read_checkpoint(checkpoint)['step']
    data = Path(cfg['data'])
    obs, = read_data(data)
    streams = np.random.SeedSequence([master, cfg['seed']]).spawn(2)
    rng, times = map(np.random.default_rng, streams)
    paths = []
    start = time.perf_counter()
    for off in range(0, draws, batch):
        paths.extend(rollout(model, [obs]*min(batch,draws-off), rng, cap=30000))
    seconds = time.perf_counter()-start
    # Independently reconstruct the proposal for the first trajectory and
    # the largest-weight trajectory. Never replace long or low-weight draws.
    logw = log_weights(paths)
    weights, summary = weight_summary(logw)
    errors = []
    for i in sorted({0, int(logw.argmax())}):
        p = paths[i]
        q, k, _, valid, _, _ = rescore(model, [p], chunk=128)
        errors.append(abs(float((q*valid).sum()) - p.log_behavior))
        np.testing.assert_allclose(float(k.sum()), p.log_reward, rtol=1e-10)
        np.testing.assert_allclose(float(q.sum()), p.log_behavior, rtol=2e-6, atol=1e-5)
    sizes = np.array([p.size for p in paths])
    row = dict(panel=obs.name, seed=cfg['seed'], step=step, master=master, batch=batch,
               snp_bins=model.snp_bins, mix=model.snp_mix if model.snp_bins else 0.,
               split_scale=model.split_scale, sampled_seconds=seconds,
               mean_decisions=float(sizes.mean()), median_decisions=float(np.median(sizes)),
               p90_decisions=float(np.quantile(sizes,.90)), max_decisions=int(sizes.max()),
               over_cap=int((sizes>cfg['cap']).sum()), mean_R=float(np.mean([p.count for p in paths])),
               max_rescore_difference=max(errors), **summary)
    projected = [biology.project(obs.to_dict(), p.timed(times)) for p in paths]
    truth = data.parent/'truth'/data.name
    if truth.is_file():
        actual = json.loads(truth.read_text())
        assert actual['name'] == obs.name
        reference = biology.project(obs.to_dict(), actual['events'])
        direct, snis = tmrca_rmse(reference, projected, weights)
        row.update(direct_vs_truth=direct, snis_vs_truth=snis)
    reference_file = data.with_name(data.stem+'_reference.json')
    if reference_file.is_file():
        ref = json.loads(reference_file.read_text())
        state = State.initial(obs, snp_bins=model.snp_bins)
        posterior = {tuple(item['action']): item['prob'] for item in ref['first_actions']}
        probs = model([state])[0][0].exp().tolist()
        total = 0.
        for a, p in zip(state.menu, probs, strict=True):
            for j in range(a.j, a.j+a.size):
                total += abs(p/a.size - posterior[a.kind, a.i, j])
        target = np.asarray(ref['mean_tmrca'])
        samples = np.stack([t.tm[np.searchsorted(t.cuts[1:], np.arange(len(target)), side='right')]
                            for t in projected])
        delta = samples.mean(0)-target
        row.update(first_action_tv=total/2, exact_log_z=ref['log_z'],
                   exact_mean_decisions=ref['mean_actions'],
                   direct_vs_exact=float(np.sqrt(np.mean(delta**2))),
                   reverse_kl_nats=float(ref['log_z']-logw.mean()))
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', nargs='+', type=Path)
    parser.add_argument('--draws', type=int, default=32)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--master', type=int, default=63021)
    parser.add_argument('--disable-guide', action='store_true',
                        help='Remove just the conflict prior at evaluation time')
    args = parser.parse_args()
    if min(args.batch, args.draws) < 1:
        parser.error('Use positive bank and batch sizes')
    torch.set_num_threads(1)
    for ck in args.checkpoint:
        row = evaluate(ck, args.draws, args.master, args.batch, args.disable_guide)
        print(json.dumps(row, allow_nan=False), flush=True)
