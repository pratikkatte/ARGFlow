"""Equal-tailed intervals and CRPS for local, pairwise TMRCA."""
import numpy as np

from evaluation.calibration import LEVELS


UNCERTAINTY_FIELDS = tuple(f"{metric}_{round(100 * level)}"
                           for metric in ("coverage", "width") for level in LEVELS) + ("tmrca_crps",)


def _blocks(bank):
    """Yield spans and times for one pair at a time, with truth in column zero."""
    starts = np.concatenate([d.cuts[:-1] for d in bank])
    owner = np.cumsum(starts == 0) - 1
    step = max(1, 240_000 // len(bank))
    for times in np.concatenate([d.tm for d in bank]).T:
        # A new local tree need not change the TMRCA of this particular pair.
        changes = np.flatnonzero((starts == 0) | np.r_[False, times[1:] != times[:-1]])
        cuts, rows = np.unique(starts[changes], return_inverse=True)
        spans = np.diff(cuts, append=bank[0].length)
        previous = np.zeros(len(bank), dtype=np.intp)
        for left in range(0, len(cuts), step):
            width = spans[left:left + step]
            ix = np.zeros((len(width), len(bank)), dtype=np.intp)
            ix[0] = previous
            mask = (rows >= left) & (rows < left + len(width))
            events = changes[mask]
            ix[rows[mask] - left, owner[events]] = events
            # Indices increase along each draw. Carry the latest index through
            # unchanged spans, including across block boundaries.
            np.maximum.accumulate(ix, axis=0, out=ix)
            previous = ix[-1]
            yield width, times[ix]


def uncertainty_metrics(truth, draws, weights):
    """Score a bank under each named set of weights, sharing each pairwise sort."""
    if not draws or not weights:
        raise ValueError("Expected draws and at least one set of weights")
    if any((d.n, d.length) != (truth.n, truth.length) for d in draws):
        raise ValueError("Mismatched haplotype panel or genome length")
    normalized = {}
    for name, weight in weights.items():
        w = np.asarray(weight, dtype=float)
        if (w.shape != (len(draws),) or not np.isfinite(w).all()
                or (w < 0).any() or abs(w.sum() - 1) > 1e-10):
            raise ValueError(f"Expected one normalized weight per draw for {name}")
        normalized[name] = w / w.sum()

    totals = {name: dict.fromkeys(UNCERTAINTY_FIELDS, 0.) for name in weights}
    for span, times in _blocks([truth, *draws]):
        actual, x = times[:, 0], times[:, 1:]
        order = np.argsort(x, axis=1)
        values = np.take_along_axis(x, order, axis=1)
        gaps = np.diff(values, axis=1)
        distances = np.abs(x - actual[:, None])
        rows = np.arange(len(span))
        for name, w in normalized.items():
            result = totals[name]
            cdf = np.cumsum(w[order], axis=1)
            cdf /= cdf[:, -1:]
            # Integral of F(1-F) equals half the mean pairwise draw distance.
            f = cdf[:, :-1]
            crps = np.sum(w * distances, axis=1) - np.sum(f * (1 - f) * gaps, axis=1)
            result["tmrca_crps"] += np.sum(span * np.maximum(0., crps))
            for level in LEVELS:
                alpha = (1 - level) / 2
                # Match the left inverse and tolerance in biology._time_metrics.
                lo = values[rows, np.argmax(cdf >= alpha - 1e-13, axis=1)]
                hi = values[rows, np.argmax(cdf >= 1 - alpha - 1e-13, axis=1)]
                suffix = round(100 * level)
                result[f"coverage_{suffix}"] += np.sum(span * ((lo <= actual) & (actual <= hi)))
                result[f"width_{suffix}"] += np.sum(span * (hi - lo))

    mass = truth.length * truth.tm.shape[1]
    return {name: {key: float(value / mass) for key, value in result.items()}
            for name, result in totals.items()}
