"""Finite-state posterior references for the tree and two-block diagnostics."""
from collections import deque
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu

from biology import project
from environment import State, read_data
from evaluation.run import validate_inputs

ROOT = Path(__file__).resolve().parent


def solve(obs):
    """Sum all legal ordered histories, including arbitrary invisible events."""
    small = obs.n == 4 and obs.m <= 10 and (not obs.rho or obs.length == 2)
    if not small and not (obs.n == 3 and obs.m <= 2 and obs.length == 3):
        raise ValueError('Use a small tree, two-block or three-tip two-link control')
    queue, ids = deque(), {}

    def index(s):
        # Future target masses are invariant to permuting lineage order.
        key = (s.pending, tuple(sorted(s.lineages)))
        if key not in ids:
            ids[key] = len(ids)
            queue.append(key)
        return ids[key]

    initial = State.initial(obs)
    index(initial)
    pairs = list(combinations(range(obs.n), 2))
    pair_masks = [(1 << i) | (1 << j) for i, j in pairs]
    blocks = list(range(obs.length)) if obs.rho else [0]
    row, col, weight, clock, done = [], [], [], [], []
    first = []
    while queue:
        key = queue.popleft()
        i = ids[key]
        s = State(obs, key[1], key[0])
        done.append(float(s.terminal))
        # Per-state costs: number of jumps, then waiting time until each pair merges.
        if s.terminal:
            clock.append([0.] * (1 + len(blocks)*len(pairs)))
            continue
        cost = [1.]
        for b in blocks:
            masks = [mask for line in s.lineages for l, r, mask in line if l <= b < r]
            cost.extend(0. if any(m & p == p for m in masks) else 1./s.rate for p in pair_masks)
        clock.append(cost)
        for a in s.menu:
            assert a.size == 1
            j = index(s.step(a))
            w = s.rate_of(a)/s.rate
            row.append(i)
            col.append(j)
            weight.append(w)
            if i == 0:
                first.append(((a.kind, a.i, a.j), j, w))

    # F = terminal + W F. An additive path cost c has mass G = c F + W G.
    n = len(ids)
    W = coo_matrix((weight, (row, col)), shape=(n, n)).tocsc()
    matrix = eye(n, format='csc') - W
    lu = splu(matrix)
    f = lu.solve(np.asarray(done))
    if not np.all(np.isfinite(f) & (f > 0)):
        raise ArithmeticError('Invalid continuation mass')
    cost = np.asarray(clock)
    g = lu.solve(f[:, None] * cost)
    residual = max(np.max(abs(matrix @ f - done)/f),
                   np.max(abs(matrix @ g - f[:, None]*cost)/f[:, None]))
    if residual > 1e-8:
        raise ArithmeticError(f'Relative residual {residual}')
    mean = g[0]/f[0]
    first_probs = [dict(action=list(a), prob=w*f[j]/f[0]) for a, j, w in first]
    np.testing.assert_allclose(sum(item['prob'] for item in first_probs), 1.)
    return dict(states=n, log_z=float(np.log(f[0])), mean_actions=float(mean[0]),
                pairs=pairs, mean_tmrca=mean[1:].reshape(len(blocks), -1).tolist(),
                first_actions=first_probs, max_scaled_residual=float(residual))


def main():
    for name in ('tree', 'blocks'):
        path = ROOT / (name+'.jsonl')
        obs, = read_data(path)
        result = solve(obs)
        x, y = validate_inputs(path, ROOT/'truth'/path.name)
        actual = project(x, y['events'])
        residual = np.asarray(result['mean_tmrca']) - actual.tm
        result['posterior_mean_vs_truth_rmse'] = float(np.sqrt(np.mean(residual**2)))
        print(name, result, flush=True)
        (ROOT/(name+'_reference.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
