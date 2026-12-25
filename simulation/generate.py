"""Deterministic independent S0–S9 observations, with truth in separate files."""
import argparse
import json
from pathlib import Path

import numpy as np

from .hudson import simulate

# n, bp, per-generation mutation rate, recombination rates.
LADDER = {
    'S3': (4, 1000, 8e-8, [8e-9]),
    'S4': (6, 3000, 3e-8, [1e-8]),
    'S5': (8, 10000, 1e-8, [1e-8]),
    'S6': (10, 25000, 1e-8, [1e-8, 5e-9, 2.5e-9]),
    'S7': (16, 25000, 1e-8, [1e-8]),
    'S8': (20, 50000, 1e-8, [1e-8]),
    'S9': (32, 100000, 1e-8, [1e-8]),
}
SPLITS = ('train', 'valid', 'test')


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        for row in rows:
            print(json.dumps(row, separators=(',', ':'), allow_nan=False), file=f)


def fixed(level):
    tips = ('10', '01') if level == 'S0' else ('10', '11', '01', '00')[:int(level[1]) + 2]
    return dict(name=level, length=2, ne=10., mu=.025, r=.025, positions=[.5, 1.5],
                genotypes=[list(map(int, t)) for t in tips])


def generate(root, levels, sizes, seed):
    if min(sizes) < 0 or seed < 0:
        raise ValueError('Split sizes and seed must be nonnegative')
    if any(level in levels for level in ('S0', 'S1', 'S2')):
        items = [fixed(x) for x in ('S0', 'S1', 'S2') if x in levels]
        for row in items:
            write(root / (row['name'] + '.jsonl'), [row])
        write(root / 'exact.jsonl', items)
    for level in levels:
        if level not in LADDER:
            continue
        n, length, mu, rates = LADDER[level]
        ne = 10000.
        expected = 4 * ne * mu * length * sum(1 / j for j in range(1, n))
        manifest = []
        for split_id, (split, size) in enumerate(zip(SPLITS, sizes)):
            xs, ys = [], []
            for rate_id, r in enumerate(rates):
                for i in range(size):
                    key = [seed, int(level[1:]), rate_id, split_id, i]
                    rng = np.random.default_rng(key)
                    name = f'{level}-{seed}-r{2**rate_id}-{split}-{i:04}'
                    attempts = 0
                    while True:
                        attempts += 1
                        x, y = simulate(name, n, length, ne, mu, r, rng)
                        if level != 'S3' or 5 <= len(x['positions']) <= 10:
                            break
                    xs.append(x)
                    ys.append(y)
                    manifest.append(dict(name=name, seed_key=key, split=split, attempts=attempts,
                                         selection='5<=SNPs<=10' if level == 'S3' else 'none',
                                         expected_snps_unselected=expected, snps=len(x['positions']),
                                         numpy=np.__version__, n=n, length=length, ne=ne, mu=mu, r=r))
            if xs:
                write(root / level / (split + '.jsonl'), xs)
                write(root / level / 'truth' / (split + '.jsonl'), ys)
                if split == 'test':
                    # Alias of the first test observation, never a new replicate.
                    write(root / (level + '.jsonl'), [xs[0]])
                print(level, split, 'SNP counts', [len(x['positions']) for x in xs])
        write(root / level / 'manifest.jsonl', manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--levels', nargs='+', choices=['S0','S1','S2',*LADDER],
                   default=['S0','S1','S2',*LADDER])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=68321)
    for split, size in zip(SPLITS, (8, 2, 3)):
        p.add_argument('--' + split, type=int, default=size, help='replicates per rate')
    a = p.parse_args()
    generate(a.out, a.levels, [a.train, a.valid, a.test], a.seed)


if __name__ == '__main__':
    main()
