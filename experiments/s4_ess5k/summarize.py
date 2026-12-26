"""Pool raw 5k S4 weights within fit, then compare final fits by paired seed.

Use `python -m experiments.s4_ess5k.summarize subtb conditional ess prefix rolling`
after running the evaluate module for each seed and arm. Choose an alternate
--out for sensitivity checks with a subset of arms, seeds or streams.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

from configuration import training_identity
from experiments.s4_conditional.reference_eval import OUT as REFERENCE, SEEDS, write
from experiments.s4_conditional.summarize import read, rmse
from experiments.s4_ess5k.evaluate import (
    BANKS, BATCH, DRAWS, MASTERS, RUN, STEP, digest, validate_masters,
)
from training import read_checkpoint
from training.metrics import weight_summary

HERE = Path(__file__).resolve().parent
LOSS_KEYS = {'objective', 'conditional_weight', 'conditional_pairs', 'ess_weight',
             'ess_prefix_mix', 'ess_window', 'tb_weight', 'lam'}


def load_stream(folder, seed, arm, master, checksum):
    prefix = folder/str(master)
    stamp = json.loads(prefix.with_suffix('.json').read_text())
    if stamp != dict(checkpoint=checksum, master=master, banks=BANKS, draws=DRAWS, batch=BATCH):
        raise ValueError(f'Wrong checkpoint or sampling settings for {prefix}')
    with np.load(prefix.with_suffix('.npz')) as archive:
        data = dict(archive)
    rows = read(prefix.with_suffix('.csv'))
    logw = data['logw']
    if logw.shape != (BANKS, DRAWS) or len(rows) != BANKS + 1:
        raise ValueError(f'Incomplete evaluation for {prefix}')
    for i, row in enumerate(rows):
        key = (row['variant'], int(row['seed']), int(row['step']), int(row['master']),
               int(row['batch']), row['bank'])
        expected = (arm, seed, STEP, master, BATCH, str(i) if i < BANKS else 'pooled')
        if key != expected or not 0 <= float(row['rescore_error']) <= 1e-4:
            raise ValueError(f'Invalid evaluation row for {prefix}, bank {i}')
        _, stats = weight_summary(logw[i] if i < BANKS else logw.ravel())
        np.testing.assert_allclose([float(row[k]) for k in stats], list(stats.values()))
    return data, rows


def pool(streams, reference):
    """Combine bank means by actual draw count or by pooled importance mass."""
    arrays = list(streams.values())
    logw = np.concatenate([d['logw'] for d in arrays])
    weights, metrics = weight_summary(logw.ravel())
    mass = weights.reshape(logw.shape).sum(axis=1)
    truth = arrays[0]['truth_tmrca']
    for d in arrays[1:]:
        np.testing.assert_array_equal(truth, d['truth_tmrca'])
    for kind in ('direct', 'snis'):
        # Ignore the stream summaries at index -1 when concatenating banks.
        means = np.concatenate([d[kind+'_tmrca'][:-1] for d in arrays])
        estimate = np.average(means, axis=0, weights=mass if kind == 'snis' else None)
        metrics[kind+'_reference_rmse'] = rmse(estimate, reference)
        metrics[kind+'_truth_rmse'] = rmse(estimate, truth)
    metrics['mean_decisions'] = np.mean([d['decisions'] for d in arrays])
    for master, d in streams.items():
        metrics[f'ess_frac_{master}'] = weight_summary(d['logw'].ravel())[1]['ess_frac']
    if not np.isfinite(list(metrics.values())).all():
        raise ArithmeticError('Nonfinite pooled statistic')
    return metrics


def paired_table(rows, arms, base):
    """95% paired Student intervals over training seeds, conditional on S4."""
    table = []
    for metric in list(rows[0])[3:]:
        values = np.asarray([row[metric] for row in rows]).reshape(-1, len(arms))
        x = values[:, arms.index(base)]
        record = dict(metric=metric, **dict(zip(arms, values.mean(0), strict=True)))
        for arm, y in zip(arms, values.T, strict=True):
            if arm == base:
                continue
            diff = y-x
            half = t.ppf(.975, len(diff)-1) * np.std(diff, ddof=1)/np.sqrt(len(diff))
            record[arm+'_minus_'+base] = diff.mean()
            record[arm+'_delta_low'] = diff.mean()-half
            record[arm+'_delta_high'] = diff.mean()+half
            record[arm+'_higher_seeds'] = int(sum(diff > 0))
        table.append(record)
    return table


def summarize(arms, masters, seeds, out):
    validate_masters(masters)
    if 'subtb' not in arms or len(arms) != len(set(arms)):
        raise ValueError('Include the subtb control and list each arm once')
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('Supply at least two distinct training seeds')
    with np.load(REFERENCE/'reference_tmrca.npz') as archive:
        reference = archive['snis_tmrca'][-1]
    rows, banks, groups = [], [], []
    for seed in seeds:
        root = RUN/'train'/str(seed)
        initial = read_checkpoint(root/'subtb/step000000.pt')['model']
        control = training_identity(json.loads((root/'subtb/config.json').read_text()))
        if control['objective'] != 'SubTB':
            raise ValueError('Expected SubTB as control')
        for arm in arms:
            train = root/arm
            cfg = training_identity(json.loads((train/'config.json').read_text()))
            diff = {k for k in set(control) | set(cfg) if control.get(k) != cfg.get(k)}
            unexpected = diff - LOSS_KEYS - {'out', 'variant'}
            if unexpected or (cfg['seed'], cfg['variant'], cfg['batch'], cfg['steps']) != (
                    seed, arm, BATCH, STEP):
                raise ValueError(f'Unmatched training settings for {train}: {unexpected}')
            torch.testing.assert_close(read_checkpoint(train/'step000000.pt')['model'],
                                       initial, rtol=0, atol=0)
            checksum = digest(train/f'step{STEP:06d}.pt')
            folder = RUN/'eval'/str(seed)/arm
            scores = json.loads((folder/'reference.json').read_text())
            if scores['checkpoint'] != checksum:
                raise ValueError(f'Stale reference scores for {train}')
            groups.extend(dict(seed=seed, variant=arm, **g) for g in scores['groups'])
            streams = {}
            for master in masters:
                streams[master], bank_rows = load_stream(folder, seed, arm, master, checksum)
                banks.extend(bank_rows)
            metrics = pool(streams, reference)
            log = [json.loads(line) for line in (train/'train.jsonl').read_text().splitlines()]
            if log[-1]['step'] != STEP:
                raise ValueError(f'Incomplete training log for {train}')
            clip = np.average([r['clip_fraction'] for r in log],
                              weights=[r['clip_updates'] for r in log])
            rows.append(dict(seed=seed, variant=arm, **metrics, **scores['metrics'],
                             seconds=log[-1]['seconds'], clip_fraction=clip))
    out.mkdir(parents=True, exist_ok=True)
    write(out/'banks.csv', banks)
    write(out/'per_seed.csv', rows)
    write(out/'first_events.csv', groups)
    table = paired_table(rows, arms, 'subtb')
    write(out/'comparison.csv', table)
    if 'conditional' in arms:
        write(out/'vs_conditional.csv', paired_table(rows, arms, 'conditional'))
    for row in table:
        print(f"{row['metric']:26}  " + "  ".join(f"{arm} {row[arm]:.6g}" for arm in arms))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', nargs='+')
    parser.add_argument('--masters', type=int, nargs='+', default=MASTERS)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--out', type=Path, default=HERE)
    torch.set_num_threads(1)
    summarize(**vars(parser.parse_args()))
