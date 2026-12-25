"""Pack live material and valid actions without genomic or state-space grids."""
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import math

import torch
import numpy as np

from environment import bits

# Python 3.9 compatibility.
_count = getattr(int, "bit_count", lambda n: bin(n).count("1"))
N_GLOBAL = 21
N_LINE = 8
N_TOKEN = 18
N_EXTRA = 9
KINDS = {"C": 0, "R": 1, "M": 2}


@lru_cache(maxsize=256)
def _neighbors(targets, positions, length):
    """Static, permutation-invariant relations between successive carrier sets."""
    out = []
    for j, mask in enumerate(targets):
        left = targets[j-1] if j else 0
        right = targets[j+1] if j+1 < len(targets) else 0
        pos = positions[j]
        size = _count(mask)
        out.append((size, left, right, (
            pos / length,
            (pos - (positions[j-1] if j else 0)) / length,
            ((positions[j+1] if right else length) - pos) / length,
            _count(mask & left) / size, _count(mask & right) / size)))
    return out


def _static(o, segs):
    """No pending masks, learned features or device references are cached."""
    n, m, L = o.n, o.m, o.length
    pos, targets = o.positions, o.targets
    data = _neighbors(targets, pos, L)
    tokens, weights, site_ids = [], [], []
    material = sum(r-l for l, r, _ in segs)
    for l, r, x in segs:
        size, span = _count(x), r-l
        desc, root = size/n, float(x == o.full)
        tokens.append((0., l/L, r/L, span/L, desc, root) + (0.,)*12)
        weights.append(span/material)
        site_ids.append(0)
        for j in range(bisect_left(pos, l), bisect_left(pos, r)):
            y = targets[j]
            count, prev, nxt, near = data[j]
            inter = _count(x & y)
            tokens.append((1., l/L, r/L, span/L, desc, root,
                           count/n, inter/size, inter/count, float(x == y), 0.,
                           _count(x & prev)/size, _count(x & nxt)/size, *near))
            weights.append(1. / m)
            site_ids.append(j+1)
    first, last = segs[0][0], segs[-1][1]
    shape = (first/L, last/L, material/L, (last-first-material)/L,
             math.log1p(len(segs)), math.log1p(len(tokens)-len(segs)))
    return (np.asarray(tokens, np.float32), np.asarray(weights, np.float32),
            np.asarray(site_ids, np.int64), shape)


_cached_static = lru_cache(maxsize=512)(_static)


def _overlap(a, b, full, length):
    """Symmetric intersection, local completion and separation features."""
    i = j = area = done = pieces = 0
    while i < len(a) and j < len(b):
        x, y, u = a[i]
        p, q, v = b[j]
        width = min(y, q) - max(x, p)
        if width > 0:
            area += width
            pieces += 1
            if (u | v) == full:
                done += width
        i += y <= q
        j += q <= y
    return (area/length, done/length, float(not area), math.log1p(pieces),
            abs(a[0][0]-b[0][0])/length, abs(a[-1][1]-b[-1][1])/length,
            max(0, a[0][0]-b[-1][1], b[0][0]-a[-1][1])/length, 0., 0.)


@dataclass
class Packed:
    globals: torch.Tensor
    lines: torch.Tensor
    tokens: torch.Tensor
    owner: torch.Tensor
    weight: torch.Tensor
    slots: torch.Tensor
    n_lines: torch.Tensor
    extra: torch.Tensor
    candidate: torch.Tensor
    event_prior: torch.Tensor
    cand_prior: torch.Tensor
    action: torch.Tensor
    bin_prior: torch.Tensor
    flow_features: torch.Tensor
    max_lines: int
    max_menu: int


def pack(states, device, pair_features=True, mutation_base="unit"):
    """Pack only visited live states. Flattening follows each state's menu order."""
    if not states or any(s.terminal for s in states):
        raise ValueError("Expected a nonempty batch of nonterminal states")
    max_lines = max(len(s.lineages) for s in states)
    max_menu = max(len(s.menu) for s in states)
    gs, lines, tokens, owner, weights, slots, nls = [], [], [], [], [], [], []
    extra, candidates, events, cand_prior, actions, bin_prior, flow = [], [], [], [], [], [], []
    zeros = (0.,) * N_EXTRA
    pending_bytes, offsets, sites = bytearray(), [], []
    for b, s in enumerate(states):
        o = s.obs
        n, m, L, k = o.n, o.m, o.length, len(s.lineages)
        pos, targets = o.positions, o.targets
        full, rem = (1 << n)-1, _count(s.pending)
        data = _neighbors(targets, pos, L)
        eligible, presenters = s.eligible, {}
        line_base = len(lines)
        nls.append(k)
        initial = k == n and rem == m
        # Dummy bit 0 is always clear and belongs to interval tokens.
        base = 8 * len(pending_bytes)
        pending_bytes.extend((s.pending << 1).to_bytes((m+8)//8, "little"))
        for i, mat in enumerate(s.material):
            segs = mat.segments
            initial = initial and len(segs) == 1 and segs[0][0] == 0 and segs[0][1] == L and _count(segs[0][2]) == 1
            index = line_base+i
            slots.append(b*max_lines+i)
            loader = _cached_static if m+len(segs) <= 4096 else _static
            token, weight, ids, shape = loader(o, segs)
            tokens.append(token)
            weights.append(weight)
            sites.append(ids)
            offsets.append(base)
            owner.append(len(token))
            active = _count(s.pending & (mat.inside | mat.outside))
            present = mat.matches & s.pending
            for j in bits(present):
                presenters[j] = index
            lines.append(shape + (math.log1p(active), math.log1p(_count(present))))
        # One entry for a coalescent pair, a splitting lineage, or an eligible
        # SNP. The final choice for a split indexes bins within the lineage.
        R = {}
        total = [0., 0., 0.]
        mut_rate = 1. if mutation_base == "unit" else o.kappa
        for off, a in enumerate(s.menu):
            kind = KINDS[a.kind]
            idx = len(candidates)
            bin_id = 0
            width = 1
            if kind == 0:
                i, j = line_base+a.i, line_base+a.j
                f = _overlap(s.lineages[a.i], s.lineages[a.j], full, L) if pair_features else zeros
                mass = 1.
            elif kind == 1:
                width = a.stop-a.j
                if a.i in R:
                    idx, bin_id = R[a.i]
                else:
                    i = j = line_base+a.i
                    segs = s.lineages[a.i]
                    links = segs[-1][1]-segs[0][0]-1
                    f = (links/L, math.log1p(links)) + (0.,)*7
                    mass = o.rho * links
                if bin_id >= 8 or width <= 0:
                    raise ValueError("Expected 1 to 8 positive-width bins per lineage")
                R[a.i] = idx, bin_id+1
            else:
                i = j = presenters[a.i]
                count, _, _, near = data[a.i]
                f = (count/n, *near, 0., 0., 0.)
                mass = mut_rate
            if idx == len(candidates):
                candidates.append((b, kind, i, j))
                cand_prior.append(math.log(mass))
                extra.append(f)
                total[kind] += mass
            actions.append((idx, bin_id, b*max_menu+off))
            bin_prior.append(math.log(width))
        if not s.menu:
            raise ValueError("No feasible action for a nonterminal state")
        events.append(tuple(math.log(x) if x else -math.inf for x in total))
        gs.append((math.log(n), math.log1p(m), math.log(L)/10.,
                   math.log(o.ne)/10., math.log1p(o.mu*1.e8)/10., math.log1p(o.r*1.e8)/10.,
                   math.log1p(o.kappa*L), math.log1p(o.rho*L),
                   math.log1p(k), math.log1p(rem), rem/max(1, m),
                   math.log1p(len(eligible)), len(eligible)/max(1, rem),
                   math.log1p(s.hazard), math.log1p(s.rate), math.log1p(s.exposure),
                   s.exposure/(n*L), total[0]/max(1, k*(k-1)/2), total[1]/s.hazard,
                   s.hazard/s.rate, math.log1p(total[0])))
        prior = rem * (math.log(o.kappa)-math.log1p(o.kappa*s.exposure)) if rem and o.kappa else 0.
        flow.append((initial, prior))

    owner = np.repeat(np.arange(len(owner), dtype=np.int64), owner)
    tokens = np.concatenate(tokens)
    weights = np.concatenate(weights)
    flags = np.unpackbits(np.frombuffer(pending_bytes, dtype=np.uint8), bitorder='little')
    tokens[:, 10] = flags[np.concatenate(sites)+np.asarray(offsets)[owner]]
    # Copy once per packed field, never once per candidate or lineage.
    def t(values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype).to(device, non_blocking=True)

    return Packed(t(gs), t(lines), t(tokens), t(owner, torch.long), t(weights),
                  t(slots, torch.long), t(nls, torch.long), t(extra),
                  t(candidates, torch.long), t(events, torch.float64),
                  t(cand_prior, torch.float64), t(actions, torch.long),
                  t(bin_prior, torch.float64), t(flow, torch.float64),
                  max_lines, max_menu)
