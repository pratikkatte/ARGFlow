"""Compare normalization windows on identical frozen-model log weights.

Pool the positive squared-weight terms of the score before the zero-mean
baseline. This isolates one coefficient in the gradient, not its full norm.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.special import softmax, logsumexp
from numpy.lib.stride_tricks import sliding_window_view

from experiments.s4_conditional.reference_eval import write
from experiments.s4_ess5k.evaluate import RUN, MASTERS
from gfn.rolling import window_scale

HERE = Path(__file__).resolve().parent


def compare(logw, n=6, window=256):
    # Reserve enough history for every weight. Use disjoint groups of six
    # in draw order and rank the same trajectories for all three estimators.
    skip = (len(logw) - window) % n
    logw = logw[skip:]
    fresh = logw[window:].reshape(-1, n)
    recent = sliding_window_view(logw, window + n)[::n]
    top = np.argsort(fresh.ravel())[-int(np.ceil(.01*fresh.size)):]
    full = softmax(2 * fresh.ravel())
    per_batch = softmax(2 * fresh, axis=1)
    scale = (1 + window/n) * np.exp(logsumexp(2*fresh, axis=1) - logsumexp(2*recent, axis=1))
    for i in [0, len(fresh)//2, -1]:
        np.testing.assert_allclose(scale[i], window_scale(fresh[i], recent[i, :window].tolist()))
    rolling = per_batch * scale[:,None]
    return dict(n=fresh.size, tail=len(top), batches=len(fresh),
                fraction_batches_with_top=len(np.unique(top//n))/len(fresh),
                global_squared_share=full[top].sum(),
                batch_squared_share=per_batch.ravel()[top].sum()/per_batch.sum(),
                rolling_squared_share=rolling.ravel()[top].sum()/rolling.sum(),
                max_scale=scale.max(), mean_scale=scale.mean())


def main():
    records = []
    with (HERE/'per_seed.csv').open() as stream:
        for row in csv.DictReader(stream):
            seed, variant = row['seed'], row['variant']
            values = []
            for key in MASTERS:
                with np.load(RUN/'eval'/seed/variant/f'{key}.npz') as data:
                    values.append(data['logw'].ravel())
            records.append(dict(seed=seed, variant=variant, **compare(np.concatenate(values))))
    write(HERE/'normalization.csv', records)
    for variant in [*dict.fromkeys(row['variant'] for row in records), 'all']:
        group = [r for r in records if variant in (r['variant'], 'all')]
        print(variant, {k: round(float(np.mean([r[k] for r in group])), 5)
                        for k in list(group[0])[2:]})


if __name__ == '__main__':
    main()
