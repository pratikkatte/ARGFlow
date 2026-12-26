"""SNP-defined bins and proposal features. No truth, target or clock changes."""
from bisect import bisect_right
from functools import lru_cache
import torch


@lru_cache(maxsize=128)
def conflicts(obs):
    """Tightest crossing pair spanning each bin, or a zero-distance sentinel.

    In a polarized infinite-sites tree, two clades must be nested or disjoint.
    For each left site it suffices to consider the nearest crossing site to
    the right of a given bin. Each left site visits each bin at most once.
    """
    edges = obs.snp_edges
    best = [(0, 0, 0)] * (len(edges)-1)
    for i, a in enumerate(obs.targets):
        start = int(obs.positions[i])+1
        first = bisect_right(edges, start)-1
        for j in range(i+1, obs.m):
            b = obs.targets[j]
            if not (a & b and a & ~b and b & ~a):
                continue
            end = int(obs.positions[j])+1
            span = end-start
            if not span:
                continue
            last = bisect_right(edges, end)-1
            for k in range(first, last):
                if not best[k][2] or span < best[k][2]:
                    best[k] = (i, j, span)
            first = last
    return tuple(best)


# Features for a coalescence or mutation's single dummy bin.
DUMMY = (1, 0., 1, 0, False, False, False)


def sparse_rows(s, i):
    """One row per nonempty bin, in exact menu order."""
    x = s.material[i]
    covered = (x.inside | x.outside) & s.pending
    active = x.inside & s.pending
    rows = conflicts(s.obs)
    bins = s._bins(i)
    first = bisect_right(s.obs.snp_edges, bins[0].j)-1
    for k, action in enumerate(bins, first):
        a, b, span = rows[k]
        live = bool(span and (covered & (1 << a)) and (covered & (1 << b)))
        yield (action.size, (action.j+action.stop-1)/(2*s.obs.length), x.links, span,
               live, live and ((active >> a) & 1), live and ((active >> b) & 1))


def bin_inputs(width, midpoint, links, span, live, left, right, mix, group=None, n=0):
    """Eight contextual features plus log base mass for a learned residual.

    Initially mix uniform links with a distribution favoring short conflicts
    still carried by this lineage. No signal means uniform links. The neural
    logits can increase or decrease any bin's probability during training.
    """
    w = width.double()
    active = live.bool() & (left.bool() | right.bool())
    distance = span.double().clamp_min(1)
    score = active.double() / distance.square()
    mass = w*score
    if group is None:
        total = mass.sum(-1, keepdim=True)
    else:
        total = mass.new_zeros(n).scatter_add_(0, group, mass)[group]
    boost = score*links / total.clamp_min(1.e-100)
    factor = torch.where(total > 0, (1.-mix) + mix*boost, 1.)
    prior = (w*factor).clamp_min(1.e-100).log()
    features = torch.stack((midpoint.float(), width.float().log1p()/10.,
                            width.float()/links.float().clamp_min(1), span.float().log1p()/10.,
                            live.float(), left.float(), right.float(), active.float()), -1)
    return features, prior


class DenseBins:
    """Absolute link bounds and conflict endpoints, constant across a rollout."""
    def __init__(self, obs, device, mix):
        self.length = obs.length
        self.mix = mix
        edges = torch.tensor(obs.snp_edges, device=device, dtype=torch.long)
        self.low, self.high = edges[:-1], edges[1:]
        pairs = torch.tensor(conflicts(obs), device=device, dtype=torch.long).reshape(-1, 3)
        self.left, self.right, self.span = pairs.unbind(1)
        self.has_sites = bool(obs.m)

    def bounds(self, first, links):
        lo = self.low.maximum(first[..., None])
        hi = self.high.minimum((first+links)[..., None])
        return lo, hi

    def inputs(self, f):
        lo, hi = self.bounds(f.first_link, f.links)
        width = (hi-lo).clamp_min(0)
        span = self.span.expand_as(width)
        if self.has_sites:
            # Site flags: 0 absent/resolved, 1 ancestral, 2 derived.
            a = f.site_flags.index_select(-1, self.left)
            b = f.site_flags.index_select(-1, self.right)
            live = (span > 0) & (a > 0) & (b > 0)
            left, right = live & (a == 2), live & (b == 2)
        else:
            live = left = right = torch.zeros_like(width, dtype=torch.bool)
        features, prior = bin_inputs(width, (lo+hi-1)/(2*self.length), f.links[..., None],
                                     span, live, left, right, self.mix)
        return features, prior, width
