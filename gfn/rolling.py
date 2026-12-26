"""Normalize the fresh second-moment gradient using recent proposal draws."""
from collections import defaultdict
import math

import numpy as np
import torch

from gfn.ess import ess_loss


def window_scale(logw, history):
    """Ratio of the batch mean square weight to the rolling mean square.

    Both arguments contain behavior log weights, detached at collection.
    Include the fresh batch itself to bound the ratio by (N+n)/n.
    """
    n = len(logw)
    if not history:
        return 1.
    recent = np.logaddexp.reduce(2. * np.asarray(history, dtype=np.float64))
    fresh = np.logaddexp.reduce(2. * np.asarray(logw, dtype=np.float64))
    return (1 + len(history)/n) * math.exp(fresh - np.logaddexp(recent, fresh))


def rolling_loss(q, k, v, mask, paths, buffer, window):
    """Scale each observation's centered gradient without rescoring old paths.

    Use only scores at collection under the corresponding policy, including
    physical breakpoint links. Use the entire FIFO, never the priority sample.
    """
    panels = defaultdict(list)
    for i, path in enumerate(paths):
        if path.source != 'policy':
            raise ValueError('Rolling ESS needs fresh policy rows first')
        panels[path.obs].append(i)
    previous = defaultdict(list)
    for path in buffer[-window:]:
        if path.source == 'policy' and path.obs in panels:
            previous[path.obs].append(path.log_reward - path.log_behavior)
    count = 0
    total, scale_sum = q[:0].sum(), 0.
    for obs, indices in panels.items():
        n = len(indices)
        if n < 2:
            continue
        lw = [paths[i].log_reward - paths[i].log_behavior for i in indices]
        scale = window_scale(lw, previous[obs])
        groups = torch.zeros(n, dtype=torch.long, device=q.device)
        loss = ess_loss(q[indices], k[indices], v[indices], mask[indices], groups, n)
        total = total + n * scale * loss
        scale_sum += n * scale
        count += n
    return total / max(1, count), scale_sum / max(1, count)
