"""Preclip policy-head gradients under each diagnostic loss on fresh S4 draws.

Run python -m experiments.s4_ess5k.fresh_gradients --workers 4 after evaluation.
To add a fit group use an arm name and --append. This regenerates the first
four evaluation banks, checks every weight and path length, and writes no
histories. Discard 256 warmup draws from scoring but retain their weights
for the first rolling window. Freeze each policy. Compare the same 3,840
fresh paths grouped by rank under each loss, including the hypothetical
whole-sample gradient. No conditional matching or optimizer updates here.

Norm share is ||sum of gradients for group|| divided by the sum of the three
group norms. Projection is signed dot(group, total) / ||total||^2. Shares
aggregate over the whole experiment for each fit before taking these ratios.
Actual dynamic training includes replay in SubTB and changes policy each step.
See gradients.py for the corresponding retrospective replay-bank analysis.
"""
import json

import numpy as np
import torch
from torch.nn.functional import pad

from configuration import ROOT
from environment import read_data
from experiments.s4_ess5k.evaluate import RUN, STEP, BANKS, BATCH, DRAWS, digest
from experiments.s4_ess5k.gradients import TAILS, add_gradient_stats, run
from gfn.ess import ess_loss
from gfn.objectives import subtb
from gfn.rolling import rolling_loss, window_scale
from importance import log_weights
from training import load_policy
from training.paths import rescore, rollout

MASTER, KEEP_BANKS = 552703, 4
WINDOW, FRESH, BLOCK, TAIL = 256, 6, 48, 39
N = KEEP_BANKS * DRAWS - WINDOW


def load_fit(seed, arm):
    checkpoint = RUN/'train'/str(seed)/arm/f'step{STEP:06d}.pt'
    prefix = RUN/'eval'/str(seed)/arm/str(MASTER)
    manifest = json.loads(prefix.with_suffix('.json').read_text())
    if manifest != dict(checkpoint=digest(checkpoint), master=MASTER,
                        banks=BANKS, batch=BATCH, draws=DRAWS):
        raise ValueError(f'Inconsistent archived evaluation at {prefix}')
    model, cfg = load_policy(checkpoint)
    assert (cfg['seed'], cfg['variant'], cfg['flow']) == (seed, arm, 'shared')
    obs, = read_data(ROOT/cfg['data'])
    for name, param in model.named_parameters():
        param.requires_grad_(not name.startswith(('encoder.', 'flow')))
    with np.load(prefix.with_suffix('.npz')) as archive:
        data = {k: archive[k][:KEEP_BANKS].flatten()
                for k in ('logw', 'decisions', 'recombinations')}
    return model, cfg, obs, data


def regenerate(model, cfg, obs, data):
    assert N % BLOCK == BLOCK % BATCH == BLOCK % FRESH == WINDOW % BATCH == 0
    for bank in range(KEEP_BANKS):
        for start in range(0, DRAWS, BATCH):
            i = bank*DRAWS + start
            key = np.random.SeedSequence([MASTER, cfg['seed'], bank, start], spawn_key=(17,))
            actions = np.random.default_rng(key.spawn(2)[0])
            with torch.inference_mode():
                paths = rollout(model, [obs]*BATCH, actions, cfg['cap'])
            np.testing.assert_allclose(log_weights(paths), data['logw'][i:i+BATCH], rtol=0, atol=1e-10)
            np.testing.assert_array_equal([p.size for p in paths], data['decisions'][i:i+BATCH])
            np.testing.assert_array_equal([p.count for p in paths], data['recombinations'][i:i+BATCH])
            yield from paths


def measure(seed, arm):
    model, cfg, obs, data = load_fit(seed, arm)
    params = [p for p in model.parameters() if p.requires_grad]
    paths = regenerate(model, cfg, obs, data)
    history = [next(paths) for _ in range(WINDOW)]
    logw = torch.from_numpy(data['logw'][WINDOW:])
    pi, pi2 = logw.softmax(0), (2*logw).softmax(0)
    ranks = logw.argsort(stable=True)
    labels = torch.ones(N, dtype=torch.long)
    labels[ranks[:TAIL]], labels[ranks[-TAIL:]] = 0, 2
    scales = torch.tensor([window_scale(data['logw'][i:i+FRESH], data['logw'][i-WINDOW:i].tolist())
                           for i in range(WINDOW, WINDOW+N, FRESH)], dtype=torch.double)
    local = (2*logw).view(-1, FRESH).softmax(1)
    mini_pi2 = local.flatten() / len(local)
    rolling_pi2 = (local * scales[:, None]).flatten() / scales.sum()
    groups = torch.arange(BLOCK) // FRESH
    losses = torch.zeros(N, dtype=torch.double)
    gradients = {}
    max_error = 0.
    for i in range(0, N, BLOCK):
        block = [next(paths) for _ in range(BLOCK)]
        sl = slice(i, i+BLOCK)
        q, k, v, mask, *_ = rescore(model, block, chunk=4096)
        scored = (k-q.detach()).sum(1)
        max_error = max(max_error, float((scored-logw[sl]).abs().max()))
        torch.testing.assert_close(scored, logw[sl], rtol=0, atol=1e-4)
        # Match the trainer's rescoring. The whole-sample normalizer uses
        # exactly the archived rollout masses for cross-block consistency.
        delta = q - k + v - pad(v[:, 1:], (0, 1))
        per_row = subtb(delta.masked_fill(~mask, 0.), mask, cfg['lam'])
        losses[sl] = per_row.detach()
        terms = dict(subtb=per_row.mean(), ess6=ess_loss(q, k, v, mask, groups, BLOCK),
                     prefix6=ess_loss(q, k, v, mask, groups, BLOCK, .5))
        coeffs = {key: torch.autograd.grad(value * (BLOCK/N), q, retain_graph=True)[0]
                  for key, value in terms.items()}
        coeffs['pooled'] = (1/N - pi2[sl,None]) * mask
        mult = scales[i//FRESH:(i+BLOCK)//FRESH].repeat_interleave(FRESH)
        coeffs['rolling'] = coeffs['ess6'] * mult[:, None]
        if i == 0:
            baseline, _ = rolling_loss(q, k, v, mask, block[:FRESH], history, WINDOW)
            exact, = torch.autograd.grad(baseline * (FRESH/N), q, retain_graph=True)
            torch.testing.assert_close(coeffs['rolling'][:FRESH], exact[:FRESH])
        for key, coeff in coeffs.items():
            if key not in gradients:
                gradients[key] = torch.zeros(3, sum(p.numel() for p in params), dtype=torch.double)
            for g in labels[sl].unique().tolist():
                grad = torch.autograd.grad(q, params, grad_outputs=coeff*(labels[sl,None] == g),
                                           retain_graph=True)
                gradients[key][g] += torch.cat([p.flatten() for p in grad]).double()
        del q, k, v, terms, per_row, delta
    assert next(paths, None) is None
    rows = []
    for g, name in enumerate(TAILS):
        ix = labels == g
        rows.append(dict(seed=seed, variant=arm, tail=name, count=int(ix.sum()),
                         fraction=float(ix.sum())/N, weight_share=float(pi[ix].sum()),
                         squared_weight_share=float(pi2[ix].sum()),
                         minibatch_squared_weight_share=float(mini_pi2[ix].sum()),
                         rolling_squared_weight_share=float(rolling_pi2[ix].sum()),
                         subtb_loss_share=float(losses[ix].sum()/losses.sum()),
                         subtb_mean_loss=float(losses[ix].mean()), max_rescore_error=max_error))
    for key, parts in gradients.items():
        add_gradient_stats(rows, key, parts)
    return rows


if __name__ == '__main__':
    run(measure, 'fresh_gradients')
