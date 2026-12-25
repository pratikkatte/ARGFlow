"""Weighted E5 reconstruction metrics from complete timed histories.

All times are in coalescent units (2 Ne generations). Intervals are half-open
and use the union of every tree boundary, including changes in time alone.
Pair summaries average uniformly over distinct unordered pairs and by bp over
the genome. Heatmaps average each pair over the genome. Rooted RF is the
symmetric difference of nontrivial clade sets. Clade Brier is mean squared
probability error over all 2**n - n - 2 proper nonsingleton tip subsets.

Physical breakpoints count individual recombinations with multiplicity.
Visible breakpoints count each link where the rooted clade set changes once.
Intensity at index j is the expected number at link j+1. Localization error
is the posterior mean minimum sum of matched absolute distances and a 5%-
of-genome penalty per unmatched event on either side. This is a total cost
in bp, not an average conditional on detecting an event.

Evaluation does not feed any truth information into the model or proposal.
"""
from dataclasses import dataclass
import numpy as np
from evaluation.calibration import Grid, LEVELS
from simulation.hudson import replay


@dataclass
class Projection:
    n: int
    length: int
    breakpoints: np.ndarray
    visible: np.ndarray
    cuts: np.ndarray
    tm: np.ndarray
    clades: tuple
    height: np.ndarray
    branch: np.ndarray


def project(obs, events):
    """Project events on all local intervals, with pairs in combinations order."""
    n, length = len(obs['genotypes']), obs['length']
    merges, _ = replay(n, length, events)
    bp = np.array(sorted(e['j'] for e in events if e['kind'] == 'R'), dtype=int)
    if any(type(e['j']) is not int for e in events if e['kind'] == 'R'):
        raise ValueError('Expected integer recombination links')
    # Replay records a merger for every span affected by a coalescence.
    # Its endpoints include all changes of local tree or merger time.
    cuts = np.array(sorted({x for row in merges for x in row[:2]}), dtype=int)
    if cuts[0] != 0 or cuts[-1] != length:
        raise ValueError('Missing local genealogy')
    grid = Grid(obs, 1, n*(n-1)//2, 0)
    grid.xs = (cuts[:-1] + cuts[1:]) / 2
    grid.grid = len(grid.xs)
    d = grid.describe(dict(name=obs['name'], local_merges=merges))
    # The scalable evaluator shuffles the order of pairs for subsampling.
    order = sorted(range(len(grid.pairs)), key=grid.pairs.__getitem__)
    tm = d['tm'][:, order]
    heights = tm.max(axis=1)
    clades = d['clades']
    visible = cuts[1:-1][[a != b for a, b in zip(clades, clades[1:])]]
    if not set(visible).issubset(set(bp)):
        raise ValueError('Topology change with no physical breakpoint')
    # Total length of a local binary tree = sum of merger ages + root age.
    branch = heights.copy()
    index = {p:i for i,p in enumerate(cuts)}
    for a,b,_,_,t in merges:
        branch[index[a]:index[b]] += t
    if not np.isclose(np.sum(np.diff(cuts)*branch), d['length'], rtol=1e-10):
        raise ValueError('Inconsistent branch-length integral')
    if any('mutations' in e for e in events):
        _validate_mutations(events, merges, obs['positions'], grid.derived, n)
    return Projection(n, length, bp, visible, cuts, tm, clades, heights, branch)


def _validate_mutations(events, merges, positions, targets, n):
    """Each assigned mutation must be on a branch alive in that interval."""
    assigned = {}
    age = 0.
    for event in events:
        for j in event.get('mutations', ()):
            if j in assigned:
                raise ValueError('Duplicate mutation')
            assigned[j] = age
        age += event['dt']
    if set(assigned) != set(range(len(positions))):
        raise ValueError('Mutation assignment does not cover the observed SNPs')
    for j, pos in enumerate(positions):
        active = {1 << i for i in range(n)}
        for a,b,p,q,t in merges:
            if t > assigned[j]:
                break
            if a <= pos < b:
                active.remove(p)
                active.remove(q)
                active.add(p | q)
        if targets[j] not in active:
            raise ValueError('Assigned mutation lacks a compatible branch')


def matching_cost(truth, prediction, penalty):
    """Minimize sum |x-y| + penalty*(missing + extra) for sorted event multisets.

    An optimal one-to-one match can be taken in sorted order (uncrossing).
    Starting from the cost of no matches, each match saves 2*penalty - |x-y|.
    The dynamic program tracks the best savings for every prediction prefix.
    """
    x = np.sort(np.asarray(truth, float))
    y = np.sort(np.asarray(prediction, float))
    if len(x) > len(y):
        x, y = y, x
    best = np.zeros(len(y)+1)
    for t in x:
        savings = best[:-1] + 2*penalty - np.abs(y-t)
        best[1:] = np.maximum.accumulate(np.maximum(best[1:], savings))
    return max(0., penalty*(len(x)+len(y)) - best[-1])


def _recombination(actual, samples, w, length, prefix, metrics, arrays):
    counts = np.array([len(a) for a in samples])
    m = len(actual)
    pmf = np.bincount(counts, weights=w, minlength=m+1)
    mean = float(np.sum(w*counts))
    # For a discrete count the CDF is constant between successive integers.
    cdf = np.cumsum(pmf)[:-1]
    crps = np.sum((cdf - (np.arange(len(cdf)) >= m))**2)
    error = [matching_cost(actual, a, .05*length) for a in samples]
    metrics.update({prefix+'count_mean':mean, prefix+'count_abs_error':abs(mean-m),
                    prefix+'count_crps':float(crps),
                    prefix+'breakpoint_error_bp':float(np.sum(w*error))})
    links = np.concatenate(samples)
    intensity = np.bincount(links, weights=np.repeat(w, counts), minlength=length)[1:]
    arrays.update({prefix+'count_pmf':pmf, prefix+'true_count':np.asarray(m),
                   prefix+'breakpoint_intensity':intensity,
                   prefix+'true_breakpoint_intensity':np.bincount(actual, minlength=length)[1:]})


def _time_metrics(x, actual, w, mass, totals):
    """x has shape intervals x pairs x draws. Avoid a draws-squared CRPS."""
    mean = np.sum(x*w, axis=-1)
    err = mean-actual
    totals['mse'] += np.sum(mass*err**2)
    totals['tmrca_mae'] += np.sum(mass*np.abs(err))
    order = np.argsort(x, axis=-1)
    vals = np.take_along_axis(x, order, axis=-1)
    cdf = np.cumsum(w[order], axis=-1)
    cdf /= cdf[..., -1:]
    f = cdf[..., :-1]
    # CRPS = E|X-y| - E|X-X'|/2. Integrating F(1-F) gives the second term.
    first = np.sum(w*np.abs(x-actual[...,None]), axis=-1)
    second = np.sum(f*(1-f)*np.diff(vals, axis=-1), axis=-1)
    totals['tmrca_crps'] += np.sum(mass*np.maximum(0.,first-second))

    def quantile(level):
        # Left inverse of the weighted empirical CDF, including atomic draws.
        k = np.argmax(cdf >= level-1e-13, axis=-1)
        return np.take_along_axis(vals, k[...,None], axis=-1)[...,0]

    for level in LEVELS:
        alpha = (1-level)/2
        lo, hi = quantile(alpha), quantile(1-alpha)
        suffix = str(round(100*level))
        totals['coverage_'+suffix] += np.sum(mass*((lo<=actual)&(actual<=hi)))
        totals['width_'+suffix] += np.sum(mass*(hi-lo))
    return mean


def _heatmap(n, vector):
    a = np.zeros((n,n))
    i,j = np.triu_indices(n, 1)
    a[i,j] = a[j,i] = vector
    return a


def evaluate(truth, draws, weights):
    """Return scalar metrics and numeric arrays from a single normalized bank.

    RMSE and MAE score pointwise posterior means. CRPS, expected RF, exact
    topology probability, equal-tailed interval coverage/width and penalized
    matching use the full weighted empirical distribution. Branch error is the
    absolute error of posterior mean total bp-integrated length divided by truth.
    """
    n, L = truth.n, truth.length
    w = np.asarray(weights,dtype=float)
    if (not draws or w.shape != (len(draws),) or not np.isfinite(w).all()
            or (w < 0).any() or abs(w.sum()-1) > 1e-10):
        raise ValueError('Expected a normalized posterior weight per draw')
    if any((d.n,d.length) != (n,L) for d in draws):
        raise ValueError('Mismatched haplotype panel or genome length')
    w = w/w.sum()
    arrays, metrics = {}, {}
    for attr, prefix in [('breakpoints',''), ('visible','visible_')]:
        _recombination(getattr(truth,attr), [getattr(d,attr) for d in draws],
                       w, L, prefix, metrics, arrays)

    # Align all summaries on the union of interval boundaries. Memory for the
    # pairwise sort is bounded by processing small blocks of genomic intervals.
    bank = [truth, *draws]
    cuts = np.unique(np.concatenate([d.cuts for d in bank]))
    widths = np.diff(cuts)/L
    starts = np.cumsum([0]+[len(d.tm) for d in bank[:-1]])
    rows = np.stack([s+np.searchsorted(d.cuts[1:],cuts[:-1],side='right')
                     for d,s in zip(bank,starts)],axis=1)
    tm = np.concatenate([d.tm for d in bank])
    height = np.concatenate([d.height for d in bank])
    branch = np.concatenate([d.branch for d in bank])
    clades = np.array([sorted(c) for d in bank for c in d.clades],dtype=np.int64)
    # All unrepresented clades have probability and truth zero. True clades
    # absent from every sample are included via the first bank member.
    unique, labels = np.unique(clades, return_inverse=True)
    labels = labels.reshape(clades.shape)
    universe = (1 << n)-n-2
    pairs = tm.shape[1]
    estimates = np.zeros(pairs)
    observed = np.zeros(pairs)
    totals = dict(mse=0.,tmrca_mae=0.,tmrca_crps=0.,rf=0.,topology_agreement=0.,
                  clade_brier=0.,height_mae=0.,height_mse=0.,branch_length=0.,
                  true_branch_length=0.)
    for level in LEVELS:
        totals['coverage_'+str(round(100*level))] = 0.
        totals['width_'+str(round(100*level))] = 0.

    step = max(1, 240000//(len(w)*pairs))
    for k in range(0,len(widths),step):
        ix = rows[k:k+step]
        actual, idx = ix[:,0], ix[:,1:]
        lengths = widths[k:k+step]
        mean = _time_metrics(tm[idx].transpose(0,2,1), tm[actual], w,
                             lengths[:,None]/pairs, totals)
        estimates += np.sum(mean*lengths[:,None], axis=0)
        observed += np.sum(tm[actual]*lengths[:,None], axis=0)
        e = np.sum(height[idx]*w,axis=1)-height[actual]
        totals['height_mae'] += np.sum(lengths*np.abs(e))
        totals['height_mse'] += np.sum(lengths*e**2)
        totals['branch_length'] += L*np.sum(lengths*np.sum(branch[idx]*w,axis=1))
        totals['true_branch_length'] += L*np.sum(lengths*branch[actual])
        if not universe:
            totals['topology_agreement'] += lengths.sum()
            continue
        y, z = labels[actual], labels[idx]
        match = np.all(z == y[:,None,:],axis=-1)
        totals['topology_agreement'] += np.sum(lengths*np.sum(w*match,axis=1))
        probs = np.zeros((len(ix),len(unique)))
        loc = np.arange(len(ix))
        np.add.at(probs,(loc[:,None,None],z),w[None,:,None])
        target = np.zeros_like(probs)
        target[loc[:,None],y] = 1
        # For binary indicator clades E|I-y| = |E[I]-y| exactly.
        totals['rf'] += np.sum(lengths[:,None]*np.abs(probs-target))
        totals['clade_brier'] += np.sum(lengths[:,None]*(probs-target)**2)/universe

    totals['tmrca_rmse'] = np.sqrt(totals.pop('mse'))
    totals['height_rmse'] = np.sqrt(totals.pop('height_mse'))
    totals['branch_relative_error'] = abs(totals['branch_length']/totals['true_branch_length']-1)
    metrics.update({k:float(v) for k,v in totals.items()})
    arrays.update(tmrca=_heatmap(n,estimates),true_tmrca=_heatmap(n,observed))
    if not np.isfinite(list(metrics.values())).all():
        raise ArithmeticError('Nonfinite reconstruction metric')
    return metrics, arrays
