"""Fixed-shape state features and action masks for one observation per batch."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .features import N_EXTRA, N_TOKEN, _neighbors


@dataclass
class TensorFeatures:
    globals: torch.Tensor
    lines: torch.Tensor
    tokens: torch.Tensor
    weight: torch.Tensor
    extra: torch.Tensor
    presenters: torch.Tensor
    counts: torch.Tensor
    active: torch.Tensor
    compatible: torch.Tensor
    eligible: torch.Tensor
    links: torch.Tensor
    rate: torch.Tensor
    flow_features: torch.Tensor
    first_link: torch.Tensor
    site_flags: torch.Tensor


class FeatureBuilder:
    """Prepare constants once, then construct features entirely on device.

    Candidate columns are upper-triangular pairs, splitting lineages and sites.
    Segment tokens precede site tokens. Absent tokens have zero pooling weight.
    """
    def __init__(self, obs, device, K, *, pair_features=True):
        if obs.n > 16:
            raise ValueError("Dense bit-count lookup supports at most 16 haplotypes")
        self.obs = obs
        self.pair_features = pair_features
        self.i, self.j = torch.triu_indices(K, K, 1, device=device)
        self.src = torch.cat((self.i, self.j))
        self.dst = torch.cat((self.j, self.i))
        self.strict = torch.cat((torch.zeros_like(self.i), torch.ones_like(self.j)))[:, None]
        self.pop = torch.tensor([x.bit_count() for x in range(1 << obs.n)],
                                dtype=torch.float32, device=device)

        # Endpoints are integers. Flooring once retains the half-open membership
        # test for the original continuous site positions.
        self.positions = torch.tensor([math.floor(p) for p in obs.positions],
                                      device=device, dtype=torch.long)
        self.targets = torch.tensor(obs.targets, device=device, dtype=torch.long)
        data = _neighbors(obs.targets, obs.positions, obs.length)
        self.prev = torch.tensor([x[1] for x in data], device=device, dtype=torch.long)
        self.next = torch.tensor([x[2] for x in data], device=device, dtype=torch.long)
        self.sizes = torch.tensor([x[0] for x in data], device=device, dtype=torch.float32)
        self.near = torch.tensor([x[3] for x in data], device=device,
                                 dtype=torch.float32).reshape(obs.m, 5)
        self.mutation = torch.tensor([(n/obs.n, *near, 0., 0., 0.) for n, _, _, near in data],
                                     device=device, dtype=torch.float32).reshape(obs.m, N_EXTRA)
        self.fixed = torch.tensor([
            math.log(obs.n), math.log1p(obs.m), math.log(obs.length)/10.,
            math.log(obs.ne)/10., math.log1p(obs.mu*1.e8)/10., math.log1p(obs.r*1.e8)/10.,
            math.log1p(obs.kappa*obs.length), math.log1p(obs.rho*obs.length)
        ], dtype=torch.float32, device=device)

    def _pairs(self, state, starts, first, last):
        """Find every intersection once in O(batch * pairs * segments) space.

        An intersection begins at a segment start on either lineage. Search
        both directions, breaking equal-start ties in the first direction.
        """
        B, _, S = starts.shape
        P = len(self.i)
        if not self.pair_features:
            return starts.new_zeros((B, P, N_EXTRA), dtype=torch.float32)
        a = state.left.index_select(1, self.src)
        b = starts.index_select(1, self.dst)
        hits = torch.searchsorted(b, a - self.strict, right=True)
        idx = (hits - 1).clamp_min(0)
        end = torch.minimum(state.right.index_select(1, self.src),
                            state.right.index_select(1, self.dst).gather(-1, idx))
        width = (end - a).clamp_min(0).masked_fill(hits == 0, 0)
        union = (state.bits.index_select(1, self.src)
                 | state.bits.index_select(1, self.dst).gather(-1, idx))

        def total(x):
            return x.reshape(B, 2, P, S).sum((1, 3))

        area = total(width)
        done = total(width.masked_fill(union != self.obs.full, 0))
        pieces = total(width > 0)
        l, r = first.index_select(1, self.i), last.index_select(1, self.i)
        u, v = first.index_select(1, self.j), last.index_select(1, self.j)
        gap = torch.maximum(l-v, u-r).clamp_min(0)
        L = self.obs.length
        pair = torch.stack((area/L, done/L, (area == 0).float(), pieces.float().log1p(),
                            (l-u).abs()/L, (r-v).abs()/L, gap/L), -1)
        return F.pad(pair, (0, 2))

    def _sites(self, state, starts, segments):
        """Gather at most one segment per site and lineage, respecting gaps."""
        B, K, _ = starts.shape
        m = self.obs.m
        pos = self.positions.expand(B, K, m).contiguous()
        if torch.compiler.is_compiling():
            # Count the starts at or before each site. Inductor can fuse this
            # small reduction but miscompiles searchsorted on broadcast sites.
            hits = (starts[..., None, :] <= pos[..., None]).sum(-1)
        else:
            hits = torch.searchsorted(starts, pos, right=True)
        idx = (hits - 1).clamp_min(0)
        covered = (hits > 0) & (pos < state.right.gather(-1, idx))
        x = state.bits.gather(-1, idx).masked_fill(~covered, 0)
        pending = state.pending[:, None, :]
        matches = x == self.targets
        present = matches & pending
        shared = x & self.targets
        inside = (shared != 0) & pending
        outside = (shared != x) & pending
        conflict = ((inside.index_select(1, self.i) & outside.index_select(1, self.j))
                    | (outside.index_select(1, self.i) & inside.index_select(1, self.j)))
        compatible = ~conflict.any(-1)
        eligible = present.any(1)
        presenters = present.long().argmax(1)

        # Site and interval tokens share their five geometric/carrier fields.
        geometry = segments.gather(2, idx[..., None].expand(-1, -1, -1, 5))
        sizes = self.pop[x].clamp_min(1.)
        inter = self.pop[shared]
        relations = torch.stack((
            self.mutation[:, 0].expand_as(sizes), inter/sizes, inter/self.sizes,
            matches.float(), pending.expand_as(x).float(),
            self.pop[x & self.prev]/sizes, self.pop[x & self.next]/sizes
        ), -1)
        sites = torch.cat((covered[..., None].float(), geometry, relations,
                           self.near.expand(B, K, m, 5)), -1)
        counts = (covered.sum(-1), (covered & pending).sum(-1), present.sum(-1))
        # Exact integers, also for mixed precision. Inactive sites have flag 0.
        flags = (covered & pending).to(torch.uint8) + inside.to(torch.uint8)
        return sites, covered.float()/max(m, 1), counts, compatible, eligible, presenters, flags

    def __call__(self, state):
        o = self.obs
        L = o.length
        B, K, _ = state.bits.shape
        live = state.bits != 0
        starts = state.left.masked_fill(~live, L)
        first, last = state.left[..., 0], state.right.amax(-1)
        span = state.right - state.left
        material = span.sum(-1)
        lengths = live.sum(-1)
        complete = state.bits == o.full
        exposure = span.masked_fill(complete, 0).sum((1, 2)).double()
        active = (exposure > 0) & ~state.overflow
        links = (last-first-1).clamp_min(0) if o.rho else torch.zeros_like(first)
        k = state.counts.double()
        pairs = k*(k-1)/2
        recombination = links.sum(-1).double()*o.rho
        hazard = pairs + recombination
        mutation = exposure*o.kappa
        rate = hazard + mutation

        size = self.pop[state.bits]
        segments = torch.stack((state.left/L, state.right/L, span/L, size/o.n,
                                complete.float()), -1)
        sites, site_weight, counts, compatible, eligible, presenters, flags = self._sites(state, starts, segments)
        covered, pending, present = counts
        compatible = compatible & (self.j < state.counts[:, None]) & active[:, None]
        eligible = eligible & active[:, None]
        presenters = presenters.masked_fill(~eligible, 0)
        links = links.masked_fill(~active[:, None], 0)

        tokens = torch.cat((F.pad(segments, (1, N_TOKEN-6)), sites), 2)
        weight = torch.cat((span/material.clamp_min(1)[..., None], site_weight), 2)
        lines = torch.stack((first/L, last/L, material/L, (last-first-material)/L,
                             lengths.float().log1p(), covered.float().log1p(),
                             pending.float().log1p(), present.float().log1p()), -1)
        split = F.pad(torch.stack((links/L, links.float().log1p()), -1), (0, N_EXTRA-2))
        extra = torch.cat((self._pairs(state, starts, first, last), split,
                           self.mutation.expand(B, -1, -1)), 1)

        rem = state.pending.sum(-1).double()
        available = eligible.sum(-1).double()
        legal = compatible.sum(-1).double()
        dynamic = torch.stack((
            k.log1p(), rem.log1p(), rem/max(1, o.m), available.log1p(), available/rem.clamp_min(1),
            hazard.log1p(), rate.log1p(), exposure.log1p(), exposure/(o.n*L),
            legal/pairs.clamp_min(1), recombination/hazard.clamp_min(1), hazard/rate.clamp_min(1),
            legal.log1p()
        ), 1)
        globals_ = torch.cat((self.fixed.expand(B, -1), dynamic.float()), 1)
        single = (lengths == 1) & (first == 0) & (last == L) & (size[..., 0] == 1)
        initial = (k == o.n) & (rem == o.m) & (single.sum(-1) == o.n)
        prior = rem*(math.log(o.kappa) - mutation.log1p()) if o.kappa else torch.zeros_like(rem)
        flow = torch.stack((initial.double(), prior), 1)
        return TensorFeatures(globals_, lines, tokens, weight, extra, presenters, state.counts,
                              active, compatible, eligible, links, rate, flow, first+1, flags)
