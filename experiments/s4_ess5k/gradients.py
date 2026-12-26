"""Compare tail contributions at frozen S4 checkpoints.

Run python -m experiments.s4_ess5k.gradients from the repository root.

Each final FIFO holds 256 fresh policy histories from the end of training.
Rank them by K/q under the final policy. The tails are 3/256 each (1.17%).
All losses are diagnostic re-evaluations at a fixed checkpoint, not a record
of optimizer updates. The whole-bank ESS term is counterfactual. The six-row
version reconstructs the last 42 complete fresh minibatches (drops the four
oldest rows), evaluating each with the same final parameters. In training,
the parameters change, replay is prioritized for SubTB and excluded from ESS.

For each term, split the policy-head gradient by path via the chain rule
before clipping, Adam, or multiplying by any loss coefficient. Signed
projection shares sum to 1 and may be negative. Norm shares divide by
the sum of the three group norms, so they ignore cancellation across groups
but still include cancellation within each group. Neither is a percentage
of individual path gradient magnitudes or a realized change in parameters.
"""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import torch
from torch.nn.functional import pad

from environment import Observation
from experiments.s4_conditional.reference_eval import SEEDS, write
from experiments.s4_ess5k.evaluate import ARMS, REPORTS, RUN, STEP, adaptive_gamma
from gfn.adaptive import adaptive_loss
from gfn.ess import ess_loss
from gfn.objectives import objective, subtb
from likelihood.history import Episode
from training import network, read_checkpoint
from training.paths import rescore

TAILS = ('lowest', 'middle', 'highest')


def load_bank(seed, arm):
    data = read_checkpoint(RUN / 'train' / str(seed) / arm / 'latest.pt')
    cfg = data['config']
    assert (data['step'], cfg['variant'], cfg['seed']) == (STEP, arm, seed)
    assert (cfg['batch'], cfg['replay'], cfg['explore'], cfg['accum']) == (8, 2, 0, 1)
    assert cfg['replay_mode'] == 'high_weight' and cfg['flow'] == 'shared'
    obs, = [Observation.from_dict(row) for row in data['observations']]
    paths = [Episode.unpack(row, {obs.name: obs}) for row in data['replay']['items']]
    assert len(paths) == 256 and all(p.source == 'policy' for p in paths)
    model = network(cfg).eval()
    model.load_state_dict(data['model'])
    for name, param in model.named_parameters():
        param.requires_grad_(not name.startswith(('encoder.', 'flow')))
    # Small forward blocks cap padding and avoid activation recomputation.
    blocks = [rescore(model, paths[i:i+16], chunk=4096)[:4] for i in range(0, len(paths), 16)]
    width = max(p.size for p in paths)
    tensors = [torch.cat([pad(x, (0, width-x.shape[1])) for x in rows])
               for rows in zip(*blocks, strict=True)]
    return cfg, [p for p in model.parameters() if p.requires_grad], tensors, paths


def adaptive_batches(q, k, mask, paths, gamma, fresh=6):
    """Fit a separate inverse temperature for each complete fresh microbatch."""
    assert len(paths) == len(q) and len(q) % fresh == 0
    batches = [slice(i, i+fresh) for i in range(0, len(q), fresh)]
    return torch.stack([adaptive_loss(q[s], k[s], mask[s], paths[s], gamma)[0]
                        for s in batches]).mean()


def measure(seed, arm):
    cfg, params, (q, k, v, mask), paths = load_bank(seed, arm)
    n = len(q)
    logw = (k - q.detach()).masked_fill(~mask, 0.).sum(1)
    pi, pi2 = logw.softmax(0), (2 * logw).softmax(0)
    ranked = logw.argsort(stable=True)
    tails = (ranked[:3], ranked[3:-3], ranked[-3:])
    delta = q - k + v - pad(v[:, 1:], (0, 1))
    losses = subtb(delta.masked_fill(~mask, 0.), mask, cfg['lam'])
    torch.testing.assert_close(losses.mean(), objective(q, k, v, mask, 'SubTB', cfg['lam']))
    whole = torch.zeros(n, dtype=torch.long)
    # FIFO order is chronological. Six fresh rows per complete training step.
    start = n % 6
    batches = torch.arange(n - start) // 6
    mini_pi2 = (2 * logw[start:]).reshape(-1, 6).softmax(1)
    mini_pi2 = pad(mini_pi2.flatten() / len(mini_pi2), (start, 0))
    terms = dict(subtb=losses.mean(), ess256=ess_loss(q, k, v, mask, whole, n),
                 ess6=ess_loss(q[start:], k[start:], v[start:], mask[start:], batches, n-start),
                 adaptive=adaptive_batches(q[start:], k[start:], mask[start:], paths[start:], adaptive_gamma()),
                 prefix6=ess_loss(q[start:], k[start:], v[start:], mask[start:], batches, n-start, .5))
    rows = []
    for name, ix in zip(TAILS, tails, strict=True):
        rows.append(dict(seed=seed, variant=arm, tail=name, count=len(ix),
                         fraction=len(ix)/n, complete_count=int((ix >= start).sum()),
                         weight_share=float(pi[ix].sum()), squared_weight_share=float(pi2[ix].sum()),
                         minibatch_squared_weight_share=float(mini_pi2[ix].sum()),
                         subtb_loss_share=float((losses[ix].sum()/losses.sum()).detach()),
                         subtb_mean_loss=float(losses[ix].detach().mean())))

    def gradient(output, vector=None):
        parts = torch.autograd.grad(output, params, grad_outputs=vector, retain_graph=True)
        return torch.cat([g.flatten().double() for g in parts])

    for kind, loss in terms.items():
        coeff, = torch.autograd.grad(loss, q, retain_graph=True)
        if kind == 'ess256':
            torch.testing.assert_close(coeff[:, 0], 1/n - pi2)
        if kind == 'ess6':
            torch.testing.assert_close(coeff[start:, 0], 1/(n-start) - mini_pi2[start:])
        parts = torch.stack([gradient(q, coeff * torch.isin(torch.arange(n), ix)[:, None])
                             for ix in tails])
        torch.testing.assert_close(parts.sum(0), gradient(loss), rtol=1e-4, atol=1e-5)
        add_gradient_stats(rows, kind, parts)
    return rows


def add_gradient_stats(rows, kind, parts):
    total = parts.sum(0)
    norms = parts.norm(dim=1)
    assert (norms > 0).all() and total.norm() > 0
    for row, part, norm in zip(rows, parts, norms, strict=True):
        row[kind+'_norm'] = norm.item()
        row[kind+'_total_norm'] = total.norm().item()
        row[kind+'_norm_share'] = (norm/norms.sum()).item()
        row[kind+'_projection'] = (part.dot(total)/total.square().sum()).item()
        row[kind+'_cosine'] = (part.dot(total)/(norm*total.norm())).item()


def _task(task):
    function, seed, arm = task
    torch.set_num_threads(1)
    start = time.monotonic()
    result = function(seed, arm)
    print(f'{arm} {seed} verified in {time.monotonic()-start:.1f}s', flush=True)
    return result


def run(function, stem):
    parser = argparse.ArgumentParser()
    parser.add_argument('arms', nargs='*', help=', '.join(ARMS))
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--append', action='store_true',
                        help='replace selected fits and preserve the others')
    args = parser.parse_args()
    arms = args.arms or ARMS
    if not set(arms) <= set(ARMS):
        parser.error('Unknown arm')
    tasks = [(function, seed, arm) for seed in args.seeds for arm in arms]
    REPORTS.mkdir(parents=True, exist_ok=True)
    table = REPORTS / f'{stem}.csv'
    fits = {}
    if args.append and table.exists():
        with table.open() as fp:
            for row in csv.DictReader(fp):
                fits.setdefault((row['variant'], int(row['seed'])), []).append(row)
    if args.workers == 1:
        batches = list(map(_task, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            batches = list(pool.map(_task, tasks))
    for (_, seed, arm), batch in zip(tasks, batches, strict=True):
        fits[arm, seed] = batch
    included = [arm for arm in ARMS if any(key[0] == arm for key in fits)]
    rows = [row for arm in included for seed in SEEDS for row in fits.get((arm, seed), [])]
    averages = []
    for arm in (*included, 'all'):
        for tail in TAILS:
            group = [row for row in rows if row['tail'] == tail and arm in (row['variant'], 'all')]
            averages.append(dict(variant=arm, tail=tail, fits=len(group),
                                 **{k: mean(float(r[k]) for r in group) for k in list(rows[0])[3:]}))
    write(table, rows)
    write(REPORTS / f'{stem}_mean.csv', averages)


if __name__ == '__main__':
    run(measure, 'gradients')
