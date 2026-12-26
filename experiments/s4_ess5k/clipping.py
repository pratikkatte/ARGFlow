"""Diagnose whether the combined gradient survives independent policy clipping."""
import csv
import json
from pathlib import Path

import numpy as np

from experiments.s4_conditional.reference_eval import write
from experiments.s4_ess5k.evaluate import RUN, STEP

HERE = Path(__file__).resolve().parent


def main():
    results = []
    with (HERE/'per_seed.csv').open() as f:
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
        scale = np.array([r.get('ess_scale', 1.) for r in log])
        factor = np.minimum(1, cfg['clip']/np.maximum(policy, 1e-100))
        subsets = dict(logged=np.arange(len(log)))
        if cfg.get('ess_window', 0):
            order = scale.argsort()
            subsets['largest_scale_decile'] = order[-len(log)//10:]
            subsets['other_scales'] = order[:-len(log)//10]
        for label, indices in subsets.items():
            results.append(dict(seed=seed, variant=arm, subset=label, n=len(indices),
                policy_clip_all_updates=all_updates, median_scale=np.median(scale[indices]),
                median_raw_policy_grad=np.median(policy[indices]),
                clip_fraction_logged=np.mean(factor[indices]<1),
                median_retained_norm_fraction=np.median(factor[indices])))
    write(HERE/'clipping.csv', results)
    for key in dict.fromkeys((r['variant'],r['subset']) for r in results):
        rows = [r for r in results if (r['variant'],r['subset'])==key]
        print(key, {k: round(float(np.mean([r[k] for r in rows])),4) for k in list(rows[0])[4:]})


if __name__ == '__main__':
    main()
