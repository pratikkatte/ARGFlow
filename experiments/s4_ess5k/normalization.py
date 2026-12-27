"""Compare normalization strategies on identical frozen-model log weights.

Pool the positive squared-weight terms of the score before the zero-mean
baseline. This isolates one coefficient in the gradient, not its full norm.
"""
import csv

import numpy as np
from scipy.special import softmax

from experiments.s4_conditional.reference_eval import write
from experiments.s4_ess5k.evaluate import MASTERS, REPORTS, RUN, adaptive_gamma
from gfn.tempering import tempered_weights


def compare(logw, n=6):
    # Compare the same complete groups of fresh paths for all three estimators.
    fresh = logw[len(logw) % n:].reshape(-1, n)
    top = np.argsort(fresh.ravel())[-int(np.ceil(.01*fresh.size)):]
    full = softmax(2 * fresh.ravel())
    per_batch = softmax(2 * fresh, axis=1)
    gamma = adaptive_gamma()
    adaptive, beta, _ = zip(*(tempered_weights(2 * row, gamma) for row in fresh))
    return dict(n=fresh.size, tail=len(top), batches=len(fresh),
                fraction_batches_with_top=len(np.unique(top//n))/len(fresh),
                global_squared_share=full[top].sum(),
                batch_squared_share=per_batch.ravel()[top].sum()/per_batch.sum(),
                adaptive_weight_share=np.asarray(adaptive).ravel()[top].sum()/len(fresh),
                min_beta=min(beta), mean_beta=np.mean(beta))


def main():
    records = []
    with (REPORTS/'per_seed.csv').open() as stream:
        for row in csv.DictReader(stream):
            seed, variant = row['seed'], row['variant']
            values = []
            for key in MASTERS:
                with np.load(RUN/'eval'/seed/variant/f'{key}.npz') as data:
                    values.append(data['logw'].ravel())
            records.append(dict(seed=seed, variant=variant, **compare(np.concatenate(values))))
    write(REPORTS/'normalization.csv', records)
    for variant in [*dict.fromkeys(row['variant'] for row in records), 'all']:
        group = [r for r in records if variant in (r['variant'], 'all')]
        print(variant, {k: round(float(np.mean([r[k] for r in group])), 5)
                        for k in list(group[0])[2:]})


if __name__ == '__main__':
    main()
