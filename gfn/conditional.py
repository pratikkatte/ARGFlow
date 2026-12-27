"""Match relative posterior probabilities of legal two-event histories.

A state represents the remaining ancestral material, not the order of its rows.
For two prefixes with the same start and end, the continuation masses cancel.
Use only integrated physical jump masses as targets, never proposal bin totals.
"""
import math

import torch

from environment import Action, State


def _survivors(n, action):
    # State.step removes affected rows and appends the newly created ones.
    removed = () if action.kind == 'M' else (
        (action.i,) if action.kind == 'R' else (action.i, action.j))
    return [i for i in range(n) if i not in removed]


def _remap(action, indices):
    if action.kind == 'M':
        return action  # indexed by site
    if action.kind == 'R':
        return Action('R', indices[action.i], action.j)  # physical link
    return Action('C', indices[action.i], indices[action.j])


def swapped_pair(state, first, second):
    """Return a legal alternative order with the same endpoint or None.

    'first' and 'second' must be recorded physical actions, not menu bins.
    Only move actions on surviving rows. A dependent action on a newly
    created lineage cannot be performed before its parent event.
    """
    n = len(state.lineages)
    survivors = _survivors(n, first)
    if ((second.kind == 'R' and second.i >= len(survivors)) or
            (second.kind == 'C' and second.j >= len(survivors))):
        return None
    before = _remap(second, survivors)
    after = _remap(first, {i: k for k, i in enumerate(_survivors(n, before))})
    if (before, after) == (first, second):
        return None
    end = state.step(first).step(second)
    try:
        other = state.step(before).step(after)
    except ValueError:
        # A mutation or merger may only become eligible after the first jump.
        return None
    if end.pending != other.pending or sorted(end.lineages) != sorted(other.lineages):
        return None
    return before, after


def pair_kl(log_target, log_proposal):
    """Row-wise forward KL for candidate paths, with columns for both orders."""
    log_p = log_target.detach().double().log_softmax(dim=-1)
    log_q = log_proposal.double().log_softmax(dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


def _pair_losses(q, k, rows, times, alt_q, alt_k):
    log_q = torch.stack((q[rows, times] + q[rows, times+1], alt_q), dim=1)
    log_k = torch.stack((k[rows, times] + k[rows, times+1], alt_k), dim=1)
    return pair_kl(log_k, log_q)


def _sparse_losses(model, paths, q, k, positions, chunk):
    rows, times, masses = [], [], []
    states, columns, widths = [], [], []
    for i, selected in enumerate(positions):
        if not selected:
            continue
        path = paths[i]
        s = State.initial(path.obs, snp_bins=model.snp_bins)
        t = 0
        for j in selected:
            while t < j:
                s = s.step(path.actions[t])
                t += 1
            swap = swapped_pair(s, path.actions[j], path.actions[j+1])
            if swap is None:
                continue
            a, b = swap
            mid = s.step(a)
            rows.append(i)
            times.append(j)
            masses.append(s.log_weight(a) + mid.log_weight(b))
            for state, action in ((s, a), (mid, b)):
                col, width = state.selection(action)
                states.append(state)
                columns.append(col)
                widths.append(math.log(width))
    if not rows:
        return q.new_empty(0)
    alt = []
    for start in range(0, len(states), chunk):
        lp, _ = model(states[start:start+chunk])
        col = torch.as_tensor(columns[start:start+chunk], device=q.device)
        alt.append(lp.gather(1, col[:, None]).squeeze(1))
    alt_q = (torch.cat(alt) - q.new_tensor(widths)).reshape(-1, 2).sum(1)
    i = torch.as_tensor(rows, device=q.device)
    j = torch.as_tensor(times, device=q.device)
    return _pair_losses(q, k, i, j, alt_q, k.new_tensor(masses))


def _reverse_actions(counts, first, second):
    """Tensor counterpart of the survivor remapping in swapped_pair."""
    a, i, j = first.unbind(1)
    b, u, v = second.unbind(1)
    # C removes two rows, R removes one, M addresses a site instead of a row.
    survivors = counts - (a != 2).long() - (a == 0).long()
    independent = (b == 2) | (torch.where(b == 0, v, u) < survivors)

    def original(x):
        x = x + ((a != 2) & (x >= i))
        return x + ((a == 0) & (x >= j))

    left = torch.where(b == 2, u, original(u))
    right = torch.where(b == 0, original(v), v)

    def remaining(x):
        return x - ((b != 2) & (x > left)).long() - ((b == 0) & (x > right)).long()

    before = torch.stack((b, left, right), 1)
    after = torch.stack((a, torch.where(a == 2, i, remaining(i)),
                         torch.where(a == 0, remaining(j), j)), 1)
    return independent, before, after


def _tensor_losses(trace, q, k, positions, chunk):
    """Score swapped physical jumps directly from a fresh or replay trace."""
    samples = [(i, j) for i, times in enumerate(positions) for j in times]
    fallback = [[] for _ in positions]
    if not samples:
        return q.new_empty(0), fallback
    rows, times = torch.as_tensor(samples, device=q.device).unbind(1)
    state, first, second = trace.pair_inputs(rows, times)
    independent, before, after = _reverse_actions(state.counts, first, second)
    # Independent jumps operate on disjoint rows or clear pending sites, so
    # their endpoint agrees up to row order whenever both orders are legal.
    # Construct the tentative midpoint, then use the policy's support masks
    # below to reject mutations/mergers enabled only by the original order.
    mid = state.step(*before.unbind(1), independent)
    # In particular, swapping C then R can require one additional lineage.
    # Keep the original sampled positions for the unbounded sparse scorer.
    for index in mid.overflow.nonzero().flatten().tolist():
        i, j = samples[index]
        fallback[i].append(j)
    active = ((mid.bits != 0) & (mid.bits != state.obs.full)).any((1, 2))
    ids = (independent & active & ~mid.overflow).nonzero().flatten()
    if not len(ids):
        return q.new_empty(0), fallback

    def both(x, y):
        return torch.cat((x.index_select(0, ids), y.index_select(0, ids)))

    actions = both(before, after)
    fields = [both(getattr(state, name), getattr(mid, name))
              for name in ('left', 'right', 'bits', 'counts', 'pending', 'overflow')]
    pieces = trace.score_chunks(actions, fields, chunk, need_value=False)
    alt_q, alt_k, _ = zip(*pieces)
    alt_q = torch.cat(alt_q).view(2, -1).sum(0)
    alt_k = torch.cat(alt_k).view(2, -1).sum(0)
    # Masked logits are -inf. Remove them before log_softmax, never after KL.
    legal = (~alt_q.isneginf()).nonzero().flatten()
    ids = ids[legal]
    return _pair_losses(q, k, rows[ids], times[ids], alt_q[legal], alt_k[legal]), fallback


def conditional_loss(model, paths, q, k, *, pairs, chunk, rng, traces=()):
    """Mean KL over valid swaps among at most 'pairs' tested positions per path.

    Use the same private RNG and path order for every backend. Tensor traces
    cover a prefix of the batch. Any untraced replay tail is scored sparsely.
    """
    positions = []
    for path in paths:
        n = path.size - 1
        positions.append(range(n) if n <= pairs else sorted(rng.choice(n, pairs, replace=False).tolist()))
    losses = []
    start = 0
    for trace in traces:
        end = start + len(trace.paths)
        if trace.runner.model is not model or trace.paths != tuple(paths[start:end]):
            raise ValueError('Conditional trace and training paths differ')
        selected = positions[start:end]
        # Oversized paths have only a prefix in the trace. Retain their
        # original sampled positions for the full sparse path below.
        for i in trace.sparse_rows:
            selected[i] = ()
        values, pending = _tensor_losses(trace, q[start:end], k[start:end], selected, chunk)
        for i in trace.sparse_rows:
            pending[i] = positions[start+i]
        positions[start:end] = pending
        losses.append(values)
        start = end
    if any(positions):
        losses.append(_sparse_losses(model, paths, q, k, positions, chunk))
    count = sum(map(len, losses))
    if not count:
        return q.new_zeros(()), 0
    return (losses[0] if len(losses) == 1 else torch.cat(losses)).mean(), count
