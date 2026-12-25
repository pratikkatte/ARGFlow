"""Fixed-shape Hudson transitions over sparse, ordered lineage intervals."""
from dataclasses import dataclass

import torch

from . import Observation, State


def _join(x, y, length):
    """Merge two [batch, 3, segments] partitions and detect capacity overflow."""
    slots = x.shape[-1]
    left, right, masks = torch.cat((x, y), dim=-1).unbind(1)
    points, order = torch.cat((left, right), dim=1).sort(dim=1)
    # At any position the two descendant sets are disjoint, so the sum of
    # their masks is the union. Combine all events at a tied boundary before
    # comparing with the preceding interval, including adjacent equal masks.
    delta = torch.cat((masks, -masks), dim=1).gather(1, order)
    after = delta.cumsum(1)
    before = torch.nn.functional.pad(after, (1, 0)).gather(1, torch.searchsorted(points, points))
    changed = (points != points.roll(-1, 1)) & (before != after)

    # Sort unused entries to the end. A stop at length is legal, but a start
    # at length always denotes padding. Count the starts before truncating.
    starts = torch.where(changed & (after != 0), points, length)
    stops = torch.where(changed & (before != 0), points, length)
    bounds, order = torch.stack((starts, stops), dim=1).sort(dim=-1)
    overflow = bounds[:, 0, slots] < length
    masks = after.gather(1, order[:, 0, :slots])
    merged = torch.cat((bounds[:, :, :slots], masks[:, None]), dim=1)
    return merged.masked_fill(bounds[:, :1, :slots] == length, 0), overflow


def _split(x, link):
    """Cut an interval or a gap and compact the two halves independently."""
    slots = x.shape[-1]
    left, right, masks = x.unbind(1)
    cut = link[:, None]
    prefix = torch.stack((left, right.minimum(cut), masks), dim=1)
    prefix = prefix.masked_fill((left >= cut)[:, None], 0)

    skip = ((right > 0) & (right <= cut)).sum(1, keepdim=True)
    index = torch.arange(slots, device=x.device) + skip
    suffix = torch.stack((left.maximum(cut), right, masks), dim=1)
    suffix = suffix.gather(2, index.clamp_max(slots - 1)[:, None].expand_as(x))
    suffix = suffix.masked_fill(((index >= slots) | (suffix[:, 2] == 0))[:, None], 0)
    return prefix, suffix


@dataclass(frozen=True)
class BatchedState:
    """One observation, with zero-padded [batch, lineages, segments] tensors.

    Lineages and their nonempty segments occupy contiguous prefixes. An
    overflowed row retains its last representable pre-action state so that
    the caller can retry with more space without losing ancestral material.
    """
    left: torch.Tensor
    right: torch.Tensor
    bits: torch.Tensor
    counts: torch.Tensor
    pending: torch.Tensor
    overflow: torch.Tensor
    obs: Observation

    @classmethod
    def initial(cls, obs, batch, device, K, S):
        if batch < 1 or K < obs.n or S < 1:
            raise ValueError("Insufficient batch or state capacity")
        if obs.n > 63 or obs.length > torch.iinfo(torch.int64).max:
            raise ValueError("Observation exceeds int64 state representation")
        left = torch.zeros((batch, K, S), device=device, dtype=torch.long)
        right, bits = torch.zeros_like(left), torch.zeros_like(left)
        right[:, :obs.n, 0] = obs.length
        bits[:, :obs.n, 0] = 1 << torch.arange(obs.n, device=device)
        return cls(left, right, bits,
                   torch.full((batch,), obs.n, device=device, dtype=torch.long),
                   torch.ones((batch, obs.m), device=device, dtype=torch.bool),
                   torch.zeros(batch, device=device, dtype=torch.bool), obs)

    @classmethod
    def from_states(cls, states, device, K, S):
        """Pack reference states outside the rollout loop."""
        if not states or any(s.obs != states[0].obs for s in states):
            raise ValueError("Expected a nonempty batch for one observation")
        obs = states[0].obs
        if obs.n > 63 or obs.length > torch.iinfo(torch.int64).max:
            raise ValueError("Observation exceeds int64 state representation")
        if any(len(s.lineages) > K or any(len(x) > S for x in s.lineages) for s in states):
            raise ValueError("Insufficient state capacity")
        rows = [[list(x) + [(0, 0, 0)] * (S - len(x)) for x in s.lineages]
                + [[(0, 0, 0)] * S] * (K - len(s.lineages)) for s in states]
        segments = torch.tensor(rows, device=device, dtype=torch.long)
        pending = [[bool(s.pending & (1 << j)) for j in range(obs.m)] for s in states]
        return cls(*segments.unbind(-1),
                   torch.tensor([len(s.lineages) for s in states], device=device, dtype=torch.long),
                   torch.tensor(pending, device=device, dtype=torch.bool),
                   torch.zeros(len(states), device=device, dtype=torch.bool), obs)

    def to_states(self):
        """Convert to the reference representation for diagnostics or fallback."""
        rows = torch.stack((self.left, self.right, self.bits), dim=-1).tolist()
        return [State(self.obs,
                      tuple(tuple(tuple(seg) for seg in x if seg[2]) for x in row[:count]),
                      sum(1 << j for j, flag in enumerate(mask) if flag))
                for row, count, mask in zip(rows, self.counts.tolist(), self.pending.tolist())]

    def step(self, kind, i, j, active):
        """Apply already validated C=0, R=1 (exact link) or M=2 actions.

        Every argument has shape [batch]. Inactive rows may carry arbitrary
        dummy indices. All tensor sizes are independent of the sampled events.
        """
        batch, capacity, slots = self.bits.shape
        active = active & ~self.overflow
        coal, split, mutate = (active & (kind == code) for code in range(3))
        lines = torch.stack((self.left, self.right, self.bits), dim=2)
        pair = torch.stack((i, j), dim=1).clamp(0, capacity - 1)
        x, y = lines.gather(1, pair[:, :, None, None].expand(batch, 2, 3, slots)).unbind(1)
        merged, too_long = _join(x, y, self.obs.length)
        prefix, suffix = _split(x, j)
        overflow = self.overflow | (coal & too_long) | (split & (self.counts == capacity))
        change = (coal | split) & ~overflow

        # Remove i, then j for C. Append the merged lineage or both split
        # pieces after the survivors, matching State.step's lineage numbering.
        first = torch.where(coal[:, None, None], merged, prefix)
        suffix = suffix.masked_fill(coal[:, None, None], 0)
        pool = torch.cat((lines, first[:, None], suffix[:, None], torch.zeros_like(first[:, None])), dim=1)
        col = torch.arange(capacity, device=lines.device)[None, :]
        src = col + (col >= i[:, None])
        src = src + (coal[:, None] & (src >= j[:, None]))
        kept = self.counts - 1 - coal.long()
        offset = col - kept[:, None]
        src = torch.where(offset < 0, src, capacity + offset.clamp_max(2))
        src = torch.where(change[:, None], src, col)
        updated = pool.gather(1, src[:, :, None, None].expand_as(lines))
        counts = torch.where(change, self.counts + split.long() - coal.long(), self.counts)
        site = torch.arange(self.obs.m, device=lines.device)
        pending = self.pending & ~(mutate[:, None] & (site == i[:, None]))
        return BatchedState(*updated.unbind(2), counts, pending, overflow, self.obs)
