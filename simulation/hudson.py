"""Unconditioned Hudson simulation, independent of the inference environment.

Half-open spans carry tip bit masks. Keep completed material until every local
MRCA is reached, including across inactive gaps. All times are in 2 Ne units.
"""
from math import isfinite


def initial(n, length):
    return [[(0, length, 1 << k)] for k in range(n)]


def complete(lines, full):
    return all(bits == full for line in lines for _, _, bits in line)


def overlay(x, y, time, merges=None):
    """Sweep two sparse maps and optionally record all local binary mergers."""
    ends = sorted({z for row in (x, y) for a, b, _ in row for z in (a, b)})
    i = j = 0
    out = []
    for a, b in zip(ends, ends[1:]):
        while i < len(x) and x[i][1] <= a:
            i += 1
        while j < len(y) and y[j][1] <= a:
            j += 1
        p = x[i][2] if i < len(x) and x[i][0] <= a else 0
        q = y[j][2] if j < len(y) and y[j][0] <= a else 0
        if p & q:
            raise ValueError('Overlapping descendants on same genomic span')
        if p and q and merges is not None:
            merges.append((a, b, p, q, time))
        if p or q:
            if out and out[-1][1] == a and out[-1][2] == p | q:
                out[-1] = (out[-1][0], b, p | q)
            else:
                out.append((a, b, p | q))
    return out


def advance(lines, kind, i, j, time, merges=None):
    if type(i) is not int or type(j) is not int or not 0 <= i < len(lines):
        raise ValueError('Bad event indices')
    if kind == 'C' and i != j and 0 <= j < len(lines):
        parent = overlay(lines[i], lines[j], time, merges)
        del lines[max(i, j)]
        del lines[min(i, j)]
        lines.append(parent)
    elif kind == 'R' and lines[i][0][0] < j < lines[i][-1][1]:
        line = lines.pop(i)
        lines.append([(a, min(j, b), d) for a, b, d in line if a < j])
        lines.append([(max(j, a), b, d) for a, b, d in line if b > j])
    else:
        raise ValueError('Illegal physical event')


def genealogy(n, length, ne, r, rng):
    """Return an uncapped, unconditional draw from the chronological prior."""
    if n < 2 or length < 1 or not (0 < ne < float('inf') and 0 <= r < float('inf')):
        raise ValueError('Invalid simulation parameters')
    lines = initial(n, length)
    events = []
    while not complete(lines, (1 << n) - 1):
        k = len(lines)
        coal = k * (k - 1) / 2
        counts = [row[-1][1] - row[0][0] - 1 for row in lines]
        rate = coal + 2 * ne * r * sum(counts)
        dt = float(rng.exponential(1 / rate))
        if rng.random() * rate < coal:
            i, j = sorted(map(int, rng.choice(k, 2, replace=False)))
            kind = 'C'
        else:
            u = int(rng.integers(sum(counts)))
            i = 0
            while u >= counts[i]:
                u -= counts[i]
                i += 1
            j = lines[i][0][0] + 1 + u
            kind = 'R'
        events.append(dict(kind=kind, i=i, j=j, dt=dt))
        advance(lines, kind, i, j, 0.)
    return events


def replay(n, length, events, kappa=0., rng=None):
    """Return local tree mergers and, optionally, a new infinite-sites overlay.

    Mutations are a Poisson point process on active span × time. Independent
    intervals and positions give distinct labelled sites, including repeated
    carrier sets. A posterior predictive draw ignores the original SNP labels.
    """
    if kappa < 0 or not isfinite(kappa):
        raise ValueError('Invalid mutation intensity')
    lines, full = initial(n, length), (1 << n) - 1
    time = 0.
    merges, sites = [], []
    for step, event in enumerate(events):
        dt = event['dt']
        if not (0 < dt < float('inf')) or complete(lines, full):
            raise ValueError('Invalid waiting time or event beyond completion')
        if rng is not None and kappa > 0:
            for row in lines:
                for a, b, mask in row:
                    if mask != full:
                        for _ in range(rng.poisson(kappa * dt * (b - a))):
                            sites.append((float(rng.uniform(a, b)), mask, step))
        time += dt
        advance(lines, event['kind'], event['i'], event['j'], time, merges)
    if not complete(lines, full):
        raise ValueError('Incomplete history')
    sites.sort()
    if any(x[0] == y[0] for x, y in zip(sites, sites[1:])):
        raise ArithmeticError('Floating-point SNP position collision')
    return merges, sites


def simulate(name, n, length, ne, mu, r, rng):
    events = genealogy(n, length, ne, r, rng)
    _, sites = replay(n, length, events, 2 * ne * mu, rng)
    obs = dict(name=name, length=length, ne=ne, mu=mu, r=r,
               positions=[x[0] for x in sites],
               genotypes=[[(mask >> i) & 1 for _, mask, _ in sites] for i in range(n)])
    # These labels describe unordered placements. They must never train the policy.
    for event in events:
        event['mutations'] = []
    for j, (_, _, step) in enumerate(sites):
        events[step]['mutations'].append(j)
    return obs, dict(name=name, events=events)
