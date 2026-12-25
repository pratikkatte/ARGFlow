"""Importance sampling on ordered discrete paths. No time density in the ratio."""
import math
import numpy as np
from scipy.special import logsumexp, xlogy


def log_weights(paths):
    values = np.array([p.log_reward - p.log_behavior for p in paths], dtype=np.float64)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite ordered-path log weight")
    return values


def normalize(logw):
    z = np.asarray(logw, dtype=np.float64)
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all():
        raise ValueError("Expected a nonempty array of finite log weights")
    center = float(z.max())
    relative = z - center
    lse = float(logsumexp(relative))
    w = np.exp(relative-lse)
    if not math.isclose(float(w.sum()), 1., rel_tol=1e-12):
        raise ArithmeticError("Importance normalization failed")
    return w, center + (lse - math.log(len(z)))


def diagnostics(logw, seconds):
    w, log_z = normalize(logw)
    n = len(w)
    ess = 1. / float(np.sum(w*w))
    ordered = np.sort(w)[::-1]
    q = np.percentile(logw, [0, 5, 25, 50, 75, 95, 100])
    return w, dict(ess=ess, ess_frac=ess/n, ess_per_second=ess/seconds,
                   max_weight=float(ordered[0]), entropy=float(-xlogy(w, w).sum()),
                   top1=float(ordered[:math.ceil(.01*n)].sum()), underflows=int((w==0).sum()),
                   log_z=log_z, z_estimate=math.exp(log_z), logw_sd=float(np.std(logw)),
                   **{f'logw_p{p}':float(v) for p,v in zip([0,5,25,50,75,95,100], q)})
