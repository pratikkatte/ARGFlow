"""Diagnose whether the combined gradient survives independent policy clipping."""
import csv
import json

import numpy as np

from experiments.s4_conditional.reference_eval import write
from experiments.s4_ess5k.evaluate import REPORTS, RUN, STEP


def main():
    results = []
    with (REPORTS/'per_seed.csv').open() as f:
        keys = [(r['seed'],r['variant']) for r in csv.DictReader(f)]
    for seed, arm in keys:
        root = RUN/'train'/seed/arm
        cfg = json.loads((root/'config.json').read_text())
        assert cfg['clip_mode']=='independent'
        log = [json.loads(s) for s in (root/'train.jsonl').read_text().splitlines()]
        counts = np.array([r['clip_updates'] for r in log])
        assert counts.sum()==STEP
        all_updates = np.average([r['clip_fraction_policy'] for r in log], weights=counts)
        policy = np.array([r['grad_policy'] for r in log])
        factor = np.minimum(1, cfg['clip']/np.maximum(policy, 1e-100))
        subsets = dict(logged=np.arange(len(log)))
        beta = None
        if cfg.get('ess_weight') and cfg.get('ess_gamma'):
            beta = np.array([r['ess_beta'] for r in log])
            order = beta.argsort()
            cutoff = max(1, len(log)//10)
            subsets['lowest_beta_decile'] = order[:cutoff]
            subsets['other_beta'] = order[cutoff:]
        for label, indices in subsets.items():
            results.append(dict(seed=seed, variant=arm, subset=label, n=len(indices),
                policy_clip_all_updates=all_updates,
                median_beta=np.median(beta[indices]) if beta is not None else None,
                median_raw_policy_grad=np.median(policy[indices]),
                clip_fraction_logged=np.mean(factor[indices]<1),
                median_retained_norm_fraction=np.median(factor[indices])))
    write(REPORTS/'clipping.csv', results)
    for key in dict.fromkeys((r['variant'],r['subset']) for r in results):
        rows = [r for r in results if (r['variant'],r['subset'])==key]
        print(key, {k: round(float(np.mean([r[k] for r in rows])),4)
                    for k in list(rows[0])[4:] if rows[0][k] is not None})


if __name__ == '__main__':
    main()
