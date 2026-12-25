"""Per-replicate SBC, posterior prediction and local tree reconstruction.

Input JSONL draws use either full chronological events or local tree mergers.
Every dataset receives equal weight, irrespective of SNP count or region size.
"""
import argparse
import csv
import itertools
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from simulation.hudson import replay

LEVELS = (.5, .8, .9, .95)


def rows(file):
    with Path(file).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def keyed(file):
    result = {}
    for row in rows(file):
        name = row['name']
        if name in result:
            raise ValueError(f'Duplicate observation or truth {name}')
        result[name] = row
    return result


def write_rows(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for item in rows for k in item))
        with Path(path).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


class Grid:
    def __init__(self, obs, grid, max_pairs, seed):
        self.obs = obs
        self.n = len(obs['genotypes'])
        self.length = obs['length']
        self.full = (1 << self.n) - 1
        self.name = obs['name']
        if grid < 1 or max_pairs < 1 or self.n < 2:
            raise ValueError('Invalid evaluation panel')
        self.grid = min(grid, self.length)
        self.xs = (np.arange(self.grid) + .5) * (self.length / self.grid)
        pairs = list(itertools.combinations(range(self.n), 2))
        rng = np.random.default_rng(seed)
        # The first pair is random even when the whole panel fits.
        self.pairs = [pairs[i] for i in rng.permutation(len(pairs))[:max_pairs]]
        self.left = np.array([1 << a for a, _ in self.pairs])
        self.right = np.array([1 << b for _, b in self.pairs])
        self.position = int(rng.integers(self.grid))
        self.derived = [sum(int(v) << i for i, v in enumerate(g))
                        for g in zip(*obs['genotypes'])]

    def describe(self, row, allow_incompatible=False):
        if row['name'] != self.name:
            raise ValueError('Record identifier mismatch')
        count, bp = None, None
        if 'events' in row:
            events = row['events']
            merges = replay(self.n, self.length, events)[0]
            links = [e['j'] for e in events if e['kind'] == 'R']
            count = len(links)
            bp = np.histogram(links, bins=self.grid, range=(0, self.length))[0]
        else:
            merges = row['local_merges']
        tm = np.zeros((self.grid, len(self.left)))
        clades = [set() for _ in self.xs]
        length = 0.
        positions = self.obs['positions']
        seen = [bits & (bits-1) == 0 for bits in self.derived]  # pendant clades
        for a, b, p, q, t in merges:
            if not (0 <= a < b <= self.length and p > 0 and q > 0 and not (p & q)
                    and p | q <= self.full and 0 < t < math.inf):
                raise ValueError('Invalid local merger')
            mask = p | q
            # Sum of branch lengths at a site is sum of merger ages plus root age.
            length += (b - a) * t * (1 + int(mask == self.full))
            for j in range(bisect_left(positions, a), bisect_left(positions, b)):
                seen[j] |= self.derived[j] == mask
            start, end = bisect_left(self.xs, a), bisect_left(self.xs, b)
            if start == end:
                continue
            hit = (((self.left & p) != 0) & ((self.right & q) != 0) |
                   ((self.left & q) != 0) & ((self.right & p) != 0))
            tm[start:end, hit] = t
            if mask != self.full:
                for j in range(start, end):
                    clades[j].add(mask)
        if not all(seen) and not allow_incompatible:
            raise ValueError(f'{self.name} has an incompatible local tree at a SNP')
        if (tm <= 0).any() or any(len(x) != self.n - 2 for x in clades):
            raise ValueError('Expected complete rooted binary trees')
        return dict(tm=tm, clades=tuple(map(frozenset, clades)), length=length, count=count,
                    bp=bp, missing=seen.count(False))


def coverage_rows(out, name, metric, actual, posterior, selected, rng):
    actual = np.atleast_1d(actual).reshape(-1)
    draws = np.array(posterior).reshape(len(posterior), -1)
    for level in LEVELS:
        low, high = np.quantile(draws, [(1-level)/2, (1+level)/2], axis=0)
        out['coverage'].append(dict(name=name, metric=metric, level=level,
                                    coverage=np.mean((actual >= low) & (actual <= high)),
                                    width=np.mean(high - low)))
    # One randomized rank per quantity per replicate. Break ties uniformly.
    x, y = draws[:, selected], actual[selected]
    rank = int((x < y).sum() + rng.integers(1 + (x == y).sum()))
    out['ranks'].append(dict(name=name, metric=metric, rank=rank, draws=len(x),
                             rank_fraction=(rank + rng.random()) / (len(x) + 1)))


def ensemble(grid, source, allow_incompatible=False):
    """Stream one dataset at a time. Keep only projected quantities."""
    seen, methods = set(), set()
    topologies = [Counter() for _ in grid.xs]
    clades = [Counter() for _ in grid.xs]
    times, lengths, counts, breakpoints, failures, chains = [], [], [], [], [], []
    for i, row in enumerate(source):
        key = (row.get('chain', '0'), row.get('draw', i))
        if key in seen:
            raise ValueError('Duplicate draw index inside a chain')
        seen.add(key)
        methods.add(row.get('method', 'argflow'))
        d = grid.describe(row, allow_incompatible)
        times.append(d['tm'])
        chains.append(key[0])
        lengths.append(d['length'])
        failures.append(d['missing'])
        if d['count'] is not None:
            counts.append(d['count'])
            breakpoints.append(d['bp'])
        for j, tree in enumerate(d['clades']):
            topologies[j][tree] += 1
            clades[j].update(tree)
    m = len(times)
    if not m or len(methods) != 1 or len(counts) not in (m, 0):
        raise ValueError(f'{grid.name} needs a homogeneous, nonempty posterior ensemble')
    return dict(tm=np.stack(times), lengths=np.array(lengths), topo=topologies, clades=clades,
                counts=np.array(counts), bp=np.array(breakpoints), failures=np.array(failures),
                chains=chains, method=next(iter(methods)), m=m)


def summarize(grid, truth, samples, rng, reference=None):
    from scipy.stats import wasserstein_distance
    out = defaultdict(list)
    name, n = grid.name, grid.n
    true = grid.describe(truth)
    m, draws = samples['m'], samples['tm']
    tm, mean = true['tm'], draws.mean(0)
    dist = np.sqrt(np.mean((mean-tm)**2))
    corr = (np.corrcoef(mean.ravel(), tm.ravel())[0, 1]
            if np.ptp(tm) > 0 and np.ptp(mean) > 0 else None)
    coverage_rows(out, name, 'pair_tmrca', tm, draws, grid.position * len(grid.pairs), rng)
    coverage_rows(out, name, 'total_branch_length', true['length'], samples['lengths'], 0, rng)
    low, high = np.quantile(draws, [.05, .95], axis=0)
    for j, x in enumerate(grid.xs):
        for k, (a, b) in enumerate(grid.pairs):
            out['pair_tmrca'].append(dict(name=name, x=x, i=a, j=b, truth=tm[j,k],
                                           mean=mean[j,k], q05=low[j,k], q95=high[j,k]))
    if true['count'] is not None and len(samples['counts']):
        coverage_rows(out, name, 'recombinations', true['count'], samples['counts'], 0, rng)
        coverage_rows(out, name, 'breakpoints_per_bin', true['bp'], samples['bp'], grid.position, rng)
        for j, x in enumerate(grid.xs):
            out['breakpoints'].append(dict(name=name, x=x, truth_count=true['bp'][j],
                expected_count=samples['bp'][:, j].mean(), p_any=(samples['bp'][:, j] > 0).mean()))
        for k, count in sorted(Counter(samples['counts']).items()):
            out['counts'].append(dict(name=name, count=k, probability=count/m, truth=true['count']))
    rf, exact, brier = [], [], []
    bins = np.zeros((10, 3))
    universe = 2**n - n - 2
    for j, (target, hist, clades) in enumerate(zip(true['clades'], samples['topo'], samples['clades'])):
        rf.append(sum(len(target ^ tree) * count / m for tree, count in hist.items()))
        exact.append(hist[target] / m)
        out['topologies'].append(dict(name=name, x=grid.xs[j], unique=len(hist),
                 p_truth=exact[-1], p_modal=max(hist.values()) / m,
                 entropy=-sum((v/m)*math.log(v/m) for v in hist.values())))
        score = 0.
        active = target | set(clades)
        for c in sorted(active):
            p, y = clades[c]/m, int(c in target)
            bins[min(9, int(10*p))] += [p, y, 1]
            score += (p-y)**2
            out['clades'].append(dict(name=name, x=grid.xs[j], mask=hex(c), probability=p, truth=y))
        if universe:
            bins[0, 2] += universe - len(active)
            brier.append(score / universe)
    for j, (pred, y, count) in enumerate(bins):
        if count:
            out['reliability'].append(dict(name=name, bin=j, mean_p=pred/count,
                                            observed=y/count, count=int(count)))
    pred_mean = 2 * grid.obs['ne'] * grid.obs['mu'] * samples['lengths']
    pred = rng.poisson(pred_mean)
    snps = len(grid.derived)
    row = dict(name=name, method=samples['method'], n=n, length=grid.length,
               snps=snps, r=grid.obs['r'], draws=m, tmrca_rmse=dist, correlation=corr,
               rf=np.mean(rf), topology_agreement=np.mean(exact),
               clade_brier=np.mean(brier) if brier else None,
               predictive_snps=pred_mean.mean(), predictive_tail=(pred >= snps).mean(),
               incompatible_snps_mean=samples['failures'].mean(),
               truth_recombinations=true['count'],
               posterior_recombinations=samples['counts'].mean() if len(samples['counts']) else None)
    if reference is not None:
        other = reference['tm'].reshape(reference['m'], -1)
        vec = draws.reshape(m, -1)
        row['reference_method'] = reference['method']
        row['mean_local_wasserstein'] = np.mean([wasserstein_distance(x, y) for x,y in zip(vec.T, other.T)])
        row['mean_local_tree_tv'] = np.mean([
            .5*sum(abs(h[t]/m-g[t]/reference['m']) for t in set(h)|set(g))
            for h,g in zip(samples['topo'], reference['topo'])])
        row['reference_incompatible_snps_mean'] = reference['failures'].mean()
    out['datasets'].append(row)
    return out


def evaluate(observed, truth, draws, out, grid=16, max_pairs=64, seed=803, reference=None,
             allow_incompatible_reference=False):
    observed, truth = keyed(observed), keyed(truth)
    if not observed:
        raise ValueError('Empty observation panel')
    tables = defaultdict(list)
    def subset(path, name):
        for row in rows(path):
            if row['name'] not in observed:
                raise ValueError('Unexpected draw, provide matching observation file')
            if row['name'] == name:
                yield row
    for name, obs in observed.items():
        # Stable across files and independent of row order.
        key = [seed, *name.encode('utf8')]
        plan = Grid(obs, grid, max_pairs, key)
        sims = ensemble(plan, subset(draws, name))
        ref = (ensemble(plan, subset(reference, name), allow_incompatible_reference)
               if reference else None)
        for k, values in summarize(plan, truth[name], sims, np.random.default_rng([*key, 1]), ref).items():
            tables[k].extend(values)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for key, values in tables.items():
        write_rows(out / (key+'.csv'), values)
    settings = dict(grid=grid, max_pairs=max_pairs, seed=seed, reference=bool(reference),
                    allow_incompatible_reference=allow_incompatible_reference)
    with (out / 'settings.json').open('x') as f:
        json.dump(settings, f, indent=2)
    return tables['datasets']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a in ('observed','truth','draws','out'):
        p.add_argument('--'+a, type=Path, required=True)
    p.add_argument('--reference', type=Path)
    p.add_argument('--allow-incompatible-reference', action='store_true')
    p.add_argument('--grid', type=int, default=16)
    p.add_argument('--max-pairs', type=int, default=64)
    p.add_argument('--seed', type=int, default=803)
    for row in evaluate(**vars(p.parse_args())):
        print(row)


if __name__ == '__main__':
    main()
