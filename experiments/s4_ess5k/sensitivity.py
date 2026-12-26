"""Report how much the largest weights affect the 5k S4 comparison."""
import csv
from pathlib import Path
import numpy as np

from experiments.s4_conditional.reference_eval import write
from experiments.s4_ess5k.evaluate import RUN, MASTERS
from training.metrics import weight_summary

HERE = Path(__file__).resolve().parent


def diagnostics(seed, variant, expected):
    # Recompute from all draws without clipping or smoothing the weights.
    streams = []
    for key in MASTERS:
        with np.load(RUN/'eval'/str(seed)/variant/f'{key}.npz') as f:
            streams.append((f['logw'].ravel(), f['recombinations'].ravel()))
    logw, rec = (np.stack(data) for data in zip(*streams))
    weights, metrics = weight_summary(logw.ravel())
    np.testing.assert_allclose(metrics['ess_frac'], expected, rtol=1e-10)
    biggest = weights.argmax()
    leverage = weights**2 / (weights @ weights)
    omit = [weight_summary(np.delete(logw, i, axis=0).ravel())[1]['ess_frac']
            for i in range(len(MASTERS))]
    return dict(seed=seed, variant=variant, ess_frac=expected,
                max_normalized_weight=weights.max(),
                max_squared_weight_share=leverage.max(),
                top10_squared_weight_share=np.sort(leverage)[-10:].sum(),
                max_weight_recombinations=rec.ravel()[biggest],
                direct_recombinations=rec.mean(), weighted_recombinations=weights @ rec.ravel(),
                **{f'without_{m}': val for m, val in zip(MASTERS, omit, strict=True)})


def summarize():
    with (HERE/'per_seed.csv').open() as f:
        rows = [diagnostics(int(r['seed']), r['variant'], float(r['ess_frac']))
                for r in csv.DictReader(f)]
    write(HERE/'sensitivity.csv', rows)
    for arm in dict.fromkeys(r['variant'] for r in rows):
        subset = [r for r in rows if r['variant'] == arm]
        print(arm, {k: round(float(np.mean([r[k] for r in subset])), 5)
                    for k in subset[0] if k not in ('seed','variant')})


if __name__ == '__main__':
    summarize()
