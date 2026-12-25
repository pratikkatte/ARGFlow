"""Pareto shape diagnostic for independent raw importance ratios.

Vehtari et al. (2024), Pareto Smoothed Importance Sampling, JMLR 25(72).
https://jmlr.org/papers/v25/19-556.html
Uses the i.i.d. tail selection and regularized generalized Pareto estimator
as in ArviZ 0.21 psislw with reff=1, stopping at the shape estimate.
https://python.arviz.org/en/v0.21.0/_modules/arviz/stats/stats.html
"""
import math

import numpy as np


def pareto_k(logw):
    """Return the fitted right-tail shape without smoothing any weights.

    Use the ceil(min(N/5, 3 sqrt(N))) largest ratios, excluding ties at
    the cutoff. An infinite result flags an unfit tail (e.g. all ties).
    A large finite estimate is a warning about the observed tail. It
    cannot establish divergence of a population moment by itself.
    """
    x = np.asarray(logw, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("Expected a nonempty vector of finite log weights")
    if x.size <= 20:
        return math.inf
    count = math.ceil(min(x.size / 5, 3 * math.sqrt(x.size)))
    offset = x.max()
    subset = np.sort(np.partition(x, -count - 1)[-count - 1:]) - offset
    threshold = max(subset[0], math.log(np.finfo(float).tiny))
    tail = subset[subset > threshold]
    n = len(tail)
    if n <= 4:
        return math.inf

    # Fit in ratio space. expm1 preserves small excesses at near ties.
    excess = np.exp(tail) * -np.expm1(threshold - tail)
    excess /= excess[-1]
    # Zhang-Stephens empirical Bayes grid in shape / scale coordinates.
    # Scaling the largest excess to one fixes the lower endpoint at -1.
    grid_size = 30 + math.isqrt(n)
    p = (np.arange(grid_size) + 0.5) / grid_size
    quartile = excess[(n + 2) // 4 - 1]
    with np.errstate(over="ignore"):
        grid = (p ** -0.5 - 1) / (3 * quartile) - 1
    if not np.all(np.isfinite(grid)):
        return math.inf
    shapes = np.log1p(np.outer(grid, excess)).mean(axis=1)
    scales = np.divide(shapes, grid, where=grid != 0,
                       out=np.full_like(grid, excess.mean()))
    loglik = -n * (np.log(scales) + shapes)
    mass = np.exp(loglik - loglik.max())
    keep = mass >= 10 * np.finfo(float).eps * mass.sum()
    center = np.average(grid[keep], weights=mass[keep])
    # Prior centered at k=0.5 with the weight of ten excesses.
    return float((np.log1p(center * excess).sum() + 5) / (n + 10))
