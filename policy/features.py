"""Pack live material and valid actions without genomic or state-space grids."""
from typing import Optional
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import math

import torch
import numpy as np

from environment import bits

N_GLOBAL = 21
N_LINE = 8
N_TOKEN = 18
N_EXTRA = 9


@lru_cache(maxsize=256)
def _neighbors(targets, positions, length):
    """Static, permutation-invariant relations between successive carrier sets."""
    out = []
    for j, mask in enumerate(targets):
        left = targets[j-1] if j else 0
        right = targets[j+1] if j+1 < len(targets) else 0
        pos = positions[j]
        size = mask.bit_count()
        out.append((size, left, right, (
            pos / length,
            (pos - (positions[j-1] if j else 0)) / length,
            ((positions[j+1] if right else length) - pos) / length,
            (mask & left).bit_count() / size, (mask & right).bit_count() / size)))
    return out


def _static(o, segs):
    """No pending masks, learned features or device references are cached."""
    n, m, L = o.n, o.m, o.length
    pos, targets = o.positions, o.targets
    data = _neighbors(targets, pos, L)
    tokens, weights, site_ids = [], [], []
    material = sum(r-l for l, r, _ in segs)
    for l, r, x in segs:
        size, span = x.bit_count(), r-l
        desc, root = size/n, float(x == o.full)
        tokens.append((0., l/L, r/L, span/L, desc, root) + (0.,)*12)
        weights.append(span/material)
        site_ids.append(0)
        for j in range(bisect_left(pos, l), bisect_left(pos, r)):
            y = targets[j]
            count, prev, nxt, near = data[j]
            inter = (x & y).bit_count()
            tokens.append((1., l/L, r/L, span/L, desc, root,
                           count/n, inter/size, inter/count, float(x == y), 0.,
                           (x & prev).bit_count()/size, (x & nxt).bit_count()/size, *near))
            weights.append(1. / m)
            site_ids.append(j+1)
    first, last = segs[0][0], segs[-1][1]
    shape = (first/L, last/L, material/L, (last-first-material)/L,
             math.log1p(len(segs)), math.log1p(len(tokens)-len(segs)))
    return (np.asarray(tokens, np.float32), np.asarray(weights, np.float32),
            np.asarray(site_ids, np.int64), shape)


# A depth with 128 paths can touch more than 512 live lineages. Reserve
# more entries for small spans without multiplying the large-token cache.
_small_static = lru_cache(maxsize=4096)(_static)
_cached_static = lru_cache(maxsize=512)(_static)


@lru_cache(maxsize=8192)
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
    snp_features: Optional[torch.Tensor] = None


def _upload(arrays, device):
    """Transfer a ragged batch in one copy. Align every field for 64-bit views."""
    if torch.device(device).type != 'cuda':
        return [torch.from_numpy(a).to(device) for a in arrays]
    sizes = [(a.nbytes + 7) // 8 * 8 for a in arrays]
    host = torch.empty(sum(sizes), dtype=torch.uint8, pin_memory=True)
    buffer = host.numpy()
    offset = 0
    for a, size in zip(arrays, sizes):
        buffer[offset:offset+a.nbytes] = a.reshape(-1).view(np.uint8)
        offset += size
    fields = host.to(device, non_blocking=True).split(sizes)
    return [x[:a.nbytes].view(torch.from_numpy(a).dtype).view(a.shape)
            for x, a in zip(fields, arrays)]


def _expand_bins(layout, n_actions):
    """Expand one row per candidate into menu indices on the policy device."""
    count, start, slot, links = layout.unbind(1)
    idx = torch.repeat_interleave(count, output_size=n_actions)
    bid = torch.arange(n_actions, device=idx.device) - start[idx]
    # Divide first so multiplying by the bin number cannot overflow on long spans.
    n, length = count[idx], links[idx]
    base, remainder = length // n, length % n
    widths = base + (bid+1)*remainder // n - bid*remainder // n
    return torch.stack((idx, bid, slot[idx]+bid), 1), widths.double().log()


def pack(states, device, pair_features=True, mutation_base="unit", snp_mix=0.5):
    """Pack only visited live states. Flattening follows each state's menu order."""
    if not states or any(s.terminal for s in states):
        raise ValueError("Expected a nonempty batch of nonterminal states")
    max_lines = max(len(s.lineages) for s in states)
    snp = states[0].snp_bins
    if any(s.snp_bins != snp for s in states):
        raise ValueError("Cannot mix breakpoint layouts within a policy call")
    if snp:
        from .snp import DUMMY, bin_inputs, sparse_rows
        bin_rows, bin_counts = [], []
    max_menu = 0
    gs, lines, tokens, owner, weights, slots, nls = [], [], [], [], [], [], []
    extra, candidates, events, cand_prior, flow = [], [], [], [], []
    spans, menu_sizes = [], []
    zeros = (0.,) * N_EXTRA
    pending_bytes, offsets, sites = bytearray(), [], []
    for b, s in enumerate(states):
        o = s.obs
        n, m, L, k = o.n, o.m, o.length, len(s.lineages)
        pos, targets = o.positions, o.targets
        full, rem = o.full, s.pending.bit_count()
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
            initial = initial and len(segs) == 1 and segs[0][0] == 0 and segs[0][1] == L and segs[0][2].bit_count() == 1
            index = line_base+i
            slots.append(b*max_lines+i)
            size = m + len(segs)
            loader = _small_static if size <= 64 else _cached_static if size <= 4096 else _static
            token, weight, ids, shape = loader(o, segs)
            tokens.append(token)
            weights.append(weight)
            sites.append(ids)
            offsets.append(base)
            owner.append(len(token))
            active = (s.pending & (mat.inside | mat.outside)).bit_count()
            present = mat.matches & s.pending
            for j in bits(present):
                presenters[j] = index
            lines.append(shape + (math.log1p(active), math.log1p(present.bit_count())))
        # Only nonempty bins appear in the sparse menu, in C, R, M order.
        total = [float(len(s.coalescences)), 0., 0.]
        menu_size = len(s.coalescences) + len(eligible)
        if snp:
            bin_rows.extend([DUMMY]*len(s.coalescences))
            bin_counts.extend([1]*len(s.coalescences))
        for a in s.coalescences:
            candidates.append((b, 0, line_base+a.i, line_base+a.j))
            spans.append(1)
            cand_prior.append(0.)
            extra.append(_overlap(s.lineages[a.i], s.lineages[a.j], full, L)
                         if pair_features else zeros)
        for i, n_bins in s.splits:
            links = s.material[i].links
            mass = o.rho * links
            candidates.append((b, 1, line_base+i, line_base+i))
            spans.append(links)
            menu_size += n_bins
            if snp:
                bin_counts.append(n_bins)
                bin_rows.extend(sparse_rows(s, i))
            cand_prior.append(math.log(mass))
            total[1] += mass
            extra.append((links/L, math.log1p(links)) + (0.,)*7)
        mut_rate = 1. if mutation_base == "unit" else o.kappa
        if snp:
            bin_rows.extend([DUMMY]*len(eligible))
            bin_counts.extend([1]*len(eligible))
        for site in eligible:
            count, _, _, near = data[site]
            i = presenters[site]
            candidates.append((b, 2, i, i))
            spans.append(1)
            cand_prior.append(math.log(mut_rate))
            total[2] += mut_rate
            extra.append((count/n, *near, 0., 0., 0.))
        if not menu_size:
            raise ValueError("No feasible action for a nonterminal state")
        max_menu = max(max_menu, menu_size)
        menu_sizes.append(menu_size)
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
    candidates = np.asarray(candidates, np.int64)
    spans = np.asarray(spans, np.int64)
    counts = np.asarray(bin_counts, np.int64) if snp else np.minimum(spans, 8)
    starts = counts.cumsum() - counts
    padding = np.arange(len(states)) * max_menu - (np.cumsum(menu_sizes) - menu_sizes)
    layout = np.column_stack((counts, starts, starts + padding[candidates[:, 0]], spans))
    *inputs, flow, layout = _upload([
        np.asarray(gs, np.float32), np.asarray(lines, np.float32), tokens, owner, weights,
        np.asarray(slots, np.int64), np.asarray(nls, np.int64), np.asarray(extra, np.float32),
        candidates, np.asarray(events, np.float64), np.asarray(cand_prior, np.float64),
        np.asarray(flow, np.float64), layout], device)
    snp_features = None
    if snp:
        count, start, slot, _ = layout.unbind(1)
        idx = torch.repeat_interleave(count, output_size=len(bin_rows))
        bid = torch.arange(len(bin_rows), device=device) - start[idx]
        actions = torch.stack((idx, bid, slot[idx]+bid), 1)
        raw, = _upload([np.asarray(bin_rows, np.float64)], device)
        snp_features, bin_prior = bin_inputs(*raw.unbind(1), snp_mix, idx, len(spans))
    else:
        actions, bin_prior = _expand_bins(layout, sum(menu_sizes))
    return Packed(*inputs, actions, bin_prior, flow, max_lines, max_menu, snp_features)
