"""Adapt the concentration of squared importance weights on fresh trajectories."""
from collections import defaultdict
import math

import numpy as np
import torch

from gfn.tempering import tempered_weights


def adaptive_loss(q, k, mask, paths, gamma):
    """Return the score surrogate, detached inverse temperature and training ESS.

    For each observation, d(loss)/d(log q_i) = 1/n - softmax(2β log w)_i.
    Average all three outputs by path count, excluding singleton observations.
    """
    panels = defaultdict(list)
    for i, path in enumerate(paths):
        if path.source != 'policy':
            raise ValueError('Adaptive ESS needs fresh policy rows first')
        panels[path.obs].append(i)

    size = len(paths)
    ratio = k[:size].detach().double() - q[:size].double()
    logw = ratio.masked_fill(~mask[:size], 0.).sum(1)
    host = logw.detach().cpu().numpy()
    total = logw[:0].sum()
    count = beta_sum = ess_sum = 0
    for indices in panels.values():
        n = len(indices)
        if n < 2:
            continue
        rows = slice(None) if n == size else indices
        weights = host[rows]
        _, beta, ess = tempered_weights(2 * weights, gamma)
        count += n
        beta_sum += n * beta
        ess_sum += n * ess
        if beta == 0:
            continue  # The limiting centered loss and its gradient both vanish.

        shifted = logw[rows] - float(weights.max())
        z = (2 * beta) * (shifted - shifted.mean())
        if 2 * beta * np.ptp(weights) < 0.5:
            # E[z] = 0. Remove the linear term before averaging near β = 0.
            log_mean = torch.log1p((torch.expm1(z) - z).mean())
        else:
            log_mean = torch.logsumexp(z, dim=0) - math.log(n)
        total = total + n * log_mean / (2 * beta)

    count = max(1, count)
    return total / count, float(beta_sum / count), float(ess_sum / count)
