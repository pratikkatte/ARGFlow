"""Paired E5.5 reconstructions for two SubTB settings and five seeds.

Within each bank, method B uses all draws directly and method C reweights
those same draws with raw self-normalized importance weights. These method
codes are independent of the training arm (A or B).

Tree scores cover every base of the region and all unordered pairs. Each local
tree contributes at its two endpoints to a difference array. This lets us
recover exact pointwise posterior means without a draws-by-bases array or a
subsampled genomic grid. Only the E5 mean, count and topology scores are needed
here. We omit time quantiles and time CRPS, which require the full local CDFs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

import biology
from importance import normalize


HERE = Path(__file__).resolve().parent
STAGE = os.environ.get('ARGFLOW_STAGE','final')
if STAGE not in ('mid','final'): raise ValueError('Bad evaluation stage')
SUBDIR = 'mid' if STAGE=='mid' else 'eval'
PLAN = json.loads((HERE / 'protocol.json').read_text())
OBS = HERE / PLAN['observation']
TRUTH = HERE / 'data/S4/truth/test.jsonl'
SEEDS, ARMS = tuple(PLAN['seeds']), tuple(PLAN['arms'])
N, REPS = PLAN['evaluation']['draws'], PLAN['evaluation']['banks']


def evaluate(truth, draws, weights):
    """Evaluate the same summaries as biology.evaluate using sparse endpoints."""
    n, length = truth.n, truth.length
    w = np.asarray(weights, dtype=float)
    if (not draws or w.shape != (len(draws),) or not np.isfinite(w).all()
            or (w < 0).any() or abs(w.sum()-1) > 1e-10):
        raise ValueError('Expected one normalized weight per complete draw')
    if any((d.n, d.length) != (n, length) for d in draws):
        raise ValueError('Inconsistent haplotype panel or region length')
    w = w / w.sum()
    start = np.concatenate([d.cuts[:-1] for d in draws])
    end = np.concatenate([d.cuts[1:] for d in draws])
    mass = np.repeat(w, [len(d.tm) for d in draws])
    true_id = np.repeat(np.arange(len(truth.tm)), np.diff(truth.cuts))

    def point_mean(attr):
        a = np.concatenate([getattr(d, attr) for d in draws])
        diff = np.zeros((length + 1,) + a.shape[1:])
        scaled = a * (mass if a.ndim == 1 else mass[:, None])
        np.add.at(diff, start, scaled)
        np.add.at(diff, end, -scaled)
        return np.cumsum(diff[:-1], axis=0)

    tm = point_mean('tm')
    tm_truth = truth.tm[true_id]
    tm_err = tm - tm_truth
    height_err = point_mean('height') - truth.height[true_id]
    branch_length = point_mean('branch').sum()
    true_branch_length = truth.branch[true_id].sum()

    # Topology agreement is a joint probability, not a product of marginal
    # clade probabilities. Sum the exact overlap with each true local tree.
    clades = [tree for d in draws for tree in d.clades]
    agreement = 0.
    rf, brier = 0., 0.
    if n > 2:
        classes = {tree: i for i, tree in enumerate(set(truth.clades))}
        tree_id = np.array([classes.get(c, -1) for c in clades])
        for a, b, tree in zip(truth.cuts[:-1], truth.cuts[1:], truth.clades):
            overlap = np.maximum(0, np.minimum(end, b) - np.maximum(start, a))
            agreement += np.sum((tree_id == classes[tree]) * overlap * mass) / length

        # The S4 universe has 56 possible proper nonsingleton clades.
        # Include all true clades even if the bank contains none of them.
        true_labels = np.array([sorted(c) for c in truth.clades])
        labels = np.array([sorted(c) for c in clades])
        all_labels = np.unique(np.concatenate((true_labels, labels)))
        labels = np.searchsorted(all_labels, labels)
        diff = np.zeros((length + 1, len(all_labels)))
        np.add.at(diff, (start[:, None], labels), mass[:, None])
        np.add.at(diff, (end[:, None], labels), -mass[:, None])
        error = np.cumsum(diff[:-1], axis=0)
        if not np.allclose(error.sum(1), n-2, rtol=0, atol=1e-9):
            raise ArithmeticError('Missing clade probability mass')
        error[np.arange(length)[:, None], np.searchsorted(all_labels, true_labels)[true_id]] -= 1.
        rf = np.abs(error).sum() / length
        brier = np.square(error).sum() / length / ((1 << n) - n - 2)
    else:
        agreement = 1.

    metrics = dict(tmrca_rmse=np.sqrt(np.square(tm_err).mean()),
                   tmrca_mae=np.abs(tm_err).mean(), rf=rf,
                   topology_agreement=agreement, clade_brier=brier,
                   height_mae=np.abs(height_err).mean(),
                   height_rmse=np.sqrt(np.square(height_err).mean()),
                   branch_length=branch_length, true_branch_length=true_branch_length,
                   branch_relative_error=abs(branch_length/true_branch_length - 1.))
    arrays = dict(tmrca=biology._heatmap(n, tm.mean(axis=0)),
                  true_tmrca=biology._heatmap(n, tm_truth.mean(axis=0)))
    for attr, prefix in [('breakpoints', ''), ('visible', 'visible_')]:
        biology._recombination(getattr(truth, attr), [getattr(d, attr) for d in draws],
                               w, length, prefix, metrics, arrays)
        pmf = arrays[prefix+'count_pmf']
        intensity = arrays[prefix+'breakpoint_intensity']
        if not (np.isclose(pmf.sum(), 1.) and
                np.isclose(intensity.sum(), np.sum(np.arange(len(pmf)) * pmf))):
            raise ArithmeticError('Inconsistent recombination totals')
    if not np.isfinite(list(metrics.values())).all():
        raise ArithmeticError('Nonfinite biological score')
    return {k: float(v) for k, v in metrics.items()}, arrays


def read_bank(path, obs, expected):
    draws, logw = [], []
    with gzip.open(path, 'rt') as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if i >= expected or row['draw'] != i:
                raise ValueError(f'Unexpected draw at {i} in {path}')
            if not np.isfinite(row['logw']) or row['logw'] != row['log_reward']-row['log_q']:
                raise ValueError(f'Inconsistent importance ratio at {i} in {path}')
            logw.append(row['logw'])
            draws.append(biology.project(obs, row['events']))
    if len(draws) != expected:
        raise ValueError(f'Incomplete bank {path}')
    return draws, np.array(logw)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_bank(out, path, obs, truth, seed, arm, rep, sources, key, checkpoint, n=N):
    """Resume each completed bank only if inputs, code and all artifacts match."""
    marker = out / f'bank_{rep:02d}.json'
    inputs = dict(sources=sources, bank=digest(path), seed=seed, arm=arm, rep=rep, n=n)
    record = json.loads(path.with_name(f'bank_{rep:02d}.json').read_text())
    expected = dict(sha256=inputs['bank'], checked=n, seed=seed, arm=arm, rep=rep,
                    key=key, checkpoint=checkpoint)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Invalid sampling manifest for {path}')
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved['inputs'] != inputs:
            raise ValueError(f'Inputs changed since {marker} was written')
        if (set(saved['arrays']) == {f'{m}_{rep}_{n}.npz' for m in 'BC'}
                and len(saved['rows']) == 2
                and all((out / name).is_file() and digest(out / name) == sha
                        for name, sha in saved['arrays'].items())):
            return saved['rows']

    tic = time.monotonic()
    draws, logw = read_bank(path, obs, n)
    rows, checksums = [], {}
    for method, w in [('B', np.full(n, 1/n)), ('C', normalize(logw)[0])]:
        metrics, arrays = evaluate(truth, draws, w)
        rows.append(dict(seed=seed, arm=arm, method=method, rep=rep, n=n, **metrics))
        detail = out / f'{method}_{rep}_{n}.npz'
        temp = detail.with_suffix('.partial')
        with temp.open('wb') as fp:
            np.savez_compressed(fp, **arrays)
        temp.replace(detail)
        checksums[detail.name] = digest(detail)
    elapsed = time.monotonic()-tic
    payload = dict(inputs=inputs, rows=rows, arrays=checksums, seconds=elapsed)
    temp = marker.with_suffix('.partial')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    temp.replace(marker)
    print(f'Bio {seed}/{arm} bank {rep:02d} verified and scored in {elapsed:.2f}s', flush=True)
    return rows


def protocol(root, seed, arm):
    path = root / 'protocol.json'
    spec = json.loads(path.read_text())
    keys = [[PLAN['evaluation']['master'], seed, PLAN['evaluation']['key_step'], i] for i in range(REPS)]
    if (spec['seed'] != seed or spec['arm'] != arm or spec['model']['seed'] != seed
            or spec['truth'] != digest(TRUTH) or spec['observation'] != digest(OBS)
            or spec['prefixes'] != [N] or spec['keys'] != keys):
        raise ValueError(f'Sampler protocol differs from E5.5 biological task in {seed}/{arm}')
    sources = {str(p.relative_to(HERE)): digest(p) for p in (
        OBS, TRUTH, HERE/'protocol.json', path, Path(__file__).resolve(),
        HERE/'biology.py', HERE/'importance.py',
        HERE/'simulation/hudson.py', HERE/'evaluation/calibration.py')}
    return sources, spec['keys'], spec['checkpoint']


def write_rows(path, rows):
    temp = path.with_suffix('.partial')
    with temp.open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def score_all(parent, wait, workers):
    obs, actual = json.loads(OBS.read_text()), json.loads(TRUTH.read_text())
    if actual['name'] != obs['name']:
        raise ValueError('Observation and truth names differ')
    truth = biology.project(obs, actual['events'])
    roots = {(s, a): parent / SUBDIR / str(s) / a for s in SEEDS for a in ARMS}
    pending = {(s, a, i) for s, a in roots for i in range(REPS)}
    results = []
    protocols = {}
    print(f'E5.5 biological scoring started for {len(pending)} banks with {workers} workers',
          flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending:
            failure = next((parent / SUBDIR).glob('*/*/failures/*.json'), None)
            if failure:
                raise RuntimeError(f'Sampling reported a failure in {failure}')
            jobs = {}
            for seed, arm, rep in sorted(pending, key=lambda item: (item[2], item[:2])):
                root = roots[seed, arm]
                if not (root / 'banks' / f'bank_{rep:02d}.json').is_file():
                    continue
                if (seed, arm) not in protocols:
                    protocols[seed, arm] = protocol(root, seed, arm)
                sources, keys, checkpoint = protocols[seed, arm]
                out = root / 'bio'
                out.mkdir(exist_ok=True)
                path = root / 'banks' / f'bank_{rep:02d}.jsonl.gz'
                job = pool.submit(score_bank, out, path, obs, truth, seed, arm, rep,
                                  sources, keys[rep], checkpoint, N)
                jobs[job] = (seed, arm, rep)
            for job in as_completed(jobs):
                results.extend(job.result())
                pending.remove(jobs[job])
            if pending and not jobs:
                if not wait:
                    raise FileNotFoundError(f'Waiting for {len(pending)} complete banks')
                time.sleep(5)
    results.sort(key=lambda row: (row['seed'], ARMS.index(row['arm']), row['rep'], row['method']))
    if [(r['seed'], r['arm'], r['rep'], r['method'], r['n']) for r in results] != [
            (s, a, i, m, N) for s, a in roots for i in range(REPS) for m in 'BC']:
        raise ValueError('Unexpected seed, arm, method, replicate or budget')
    for (seed, arm), root in roots.items():
        if protocol(root, seed, arm) != protocols[seed, arm]:
            raise ValueError(f'Inputs changed during scoring in {seed}/{arm}')
        write_rows(root / 'bio' / 'metrics.csv',
                   [r for r in results if r['seed'] == seed and r['arm'] == arm])
    write_rows(parent / (STAGE+'_biology.csv'), results)
    print(f'{len(results)} paired biological score rows across {len(SEEDS)} seeds '
          f'and {len(ARMS)} arms', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true',
                        help='Wait for each complete bank while sampling proceeds')
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    score_all(HERE / 'results', args.wait, args.workers)


if __name__ == '__main__':
    main()
