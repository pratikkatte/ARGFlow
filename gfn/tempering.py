"""Adaptive training weights (Choi et al., 2026, Eq. 15)."""
import numpy as np


def tempered_weights(log_weights, gamma):
    """Return probabilities, largest feasible beta in [0,1], and effective size.

    The caller supplies twice the log weight of each fresh policy draw.
    The search stays outside the gradient graph and never modifies raw weights.
    """
    x = np.asarray(log_weights, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty vector of finite log weights")
    if not 0 < gamma <= 1:
        raise ValueError("Expected gamma in (0, 1]")
    x = x - x.max()
    n = len(x)
    if not x.any() or gamma == 1:
        return np.full(n, 1. / n), float(not x.any()), float(n)

    def distribution(beta):
        p = np.exp(beta * x)
        p /= p.sum()
        return p, beta, float(1. / (p @ p))

    target = gamma * n
    raw = distribution(1.)
    if raw[2] >= target:
        return raw
    # ESS decreases with beta. Keep the feasible end of the bracket.
    best, high = distribution(0.), 1.
    for _ in range(40):
        candidate = distribution((best[1] + high) / 2)
        if candidate[2] >= target:
            best = candidate
        else:
            high = candidate[1]
    return best
