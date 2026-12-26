"""Combine fresh S4 banks using raw weights and compare models seed by seed."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from configuration import training_identity
from experiments.s4_conditional.reference_eval import HERE, OUT, SEEDS, write
from training.metrics import weight_summary

STREAMS = [('eval', 421731), ('repeat', 718204)]
ARMS = ('subtb', 'conditional', 'beta1')


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def rmse(estimate, ref):
    return np.sqrt(np.mean((estimate - ref)**2))


def pool(seed, arm, reference):
    """Each row of a bank matrix already averages all 1,024 draws in that bank."""
    arrays = []
    banks = []
    for name, master in STREAMS:
        prefix = OUT / name / f'{arm}-{seed}'
        with np.load(prefix.with_suffix('.npz')) as f:
            d = dict(f)
        rows = read(prefix.with_suffix('.csv'))
        assert rows[-1]['bank'] == 'pooled' and len(rows) == 9
        assert d['logw'].shape == (8, 1024)
        assert all((r['variant'], int(r['seed']), int(r['step']), int(r['master']), int(r['batch']))
                   == (arm, seed, 2000, master, 8) for r in rows)
        for i, row in enumerate(rows[:-1]):
            assert int(row['bank']) == i
            assert float(row['rescore_error']) < 1e-4
            np.testing.assert_allclose(weight_summary(d['logw'][i])[1]['ess'], float(row['ess']))
        for row in rows:
            row['stream'] = name
        banks.extend(rows)
        arrays.append(d)
    np.testing.assert_array_equal(arrays[0]['truth_tmrca'], arrays[1]['truth_tmrca'])
    logw = np.concatenate([x['logw'] for x in arrays])
    w, metrics = weight_summary(logw.ravel())
    bank_mass = w.reshape(logw.shape).sum(1)
    for kind in ['direct', 'snis']:
        means = np.concatenate([x[kind+'_tmrca'][:-1] for x in arrays])
        mix = np.full(len(means), 1/len(means)) if kind == 'direct' else bank_mass
        combined = np.einsum('i,ijk->jk', mix, means)
        metrics[kind+'_reference_rmse'] = rmse(combined, reference)
        metrics[kind+'_truth_rmse'] = rmse(combined, arrays[0]['truth_tmrca'])
    metrics['mean_decisions'] = np.mean([x['decisions'] for x in arrays])
    for (name, _), d in zip(STREAMS, arrays):
        metrics[name+'_ess_frac'] = weight_summary(d['logw'].ravel())[1]['ess_frac']
    return metrics, banks


def main():
    with np.load(OUT / 'reference_tmrca.npz') as archive:
        reference = archive['snis_tmrca'][-1]
    scores = {(int(r['seed']), r['variant']): r for r in read(HERE / 'reference_eval.csv')
              if int(r['step']) == 2000}
    swaps = {(int(r['seed']), r['variant']): r for r in read(HERE / 'heldout_pairs.csv')
             if r['event_pair'] == 'all'}
    for row in read(HERE / 'reference_beta1.csv'):
        if row['variant'] == 'beta1':
            scores[(int(row['seed']), 'beta1')] = row
    for row in read(HERE / 'heldout_beta1.csv'):
        if row['event_pair'] == 'all':
            swaps[(int(row['seed']), 'beta1')] = row
    all_banks, rows = [], []
    for seed in SEEDS:
        configs = []
        for arm in ARMS:
            key = (seed, arm)
            train = OUT / 'train' / str(seed) / arm
            cfg = training_identity(json.loads((train / 'config.json').read_text()))
            assert cfg.pop('objective') == ('SubTB' if arm == 'subtb' else 'ConditionalSubTB')
            assert cfg.pop('conditional_weight') == (1. if arm == 'beta1' else 10.)
            cfg.pop('out')
            cfg.pop('variant')
            configs.append(cfg)
            history = [json.loads(x) for x in (train / 'train.jsonl').read_text().splitlines()]
            assert history[-1]['step'] == 2000
            metrics, banks = pool(seed, arm, reference)
            all_banks.extend(banks)
            rows.append(dict(seed=seed, variant=arm, **metrics,
                             swap_kl_nats=float(swaps[key]['kl_nats']),
                             forward_kl_nats=float(scores[key]['forward_kl_nats']),
                             first_action_tv=float(scores[key]['first_action_tv']),
                             seconds=history[-1]['seconds'],
                             clip_fraction=np.average([r['clip_fraction'] for r in history],
                                                      weights=[r['clip_updates'] for r in history])))
        assert configs[0] == configs[1] == configs[2]
    write(HERE / 'banks.csv', all_banks)
    write(HERE / 'per_seed.csv', rows)
    table = []
    for metric in list(rows[0])[3:]:
        results = np.array([r[metric] for r in rows]).reshape(-1, len(ARMS))
        x = results[:, 0]
        record = dict(metric=metric, subtb=x.mean())
        for arm, y in zip(ARMS[1:], results.T[1:], strict=True):
            diff = y-x
            half = t.ppf(.975, len(diff)-1) * np.std(diff, ddof=1)/np.sqrt(len(diff))
            record[arm] = y.mean()
            record[arm+'_minus_subtb'] = diff.mean()
            record[arm+'_delta_low'] = diff.mean()-half
            record[arm+'_delta_high'] = diff.mean()+half
            record[arm+'_higher_seeds'] = int(sum(diff > 0))
        print(f"{metric:25}  " + "  ".join(f"{arm} {record[arm]:.6g}" for arm in ARMS))
        table.append(record)
    write(HERE / 'comparison.csv', table)


if __name__ == '__main__':
    main()
