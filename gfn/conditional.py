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


def _reverse_actions(counts, first, second):
    """Remap independent jumps in parallel, preserving physical links and SNP IDs."""
    a, i, j = first.unbind(1)
    b, k, l = second.unbind(1)
    # A merge or split can only move ahead of the first jump when it consumes
    # surviving rows. New rows always occur at the end. Mutations index SNPs.
    remaining = counts - (a != 2).long() - (a == 0).long()
    independent = (b == 2) | (torch.where(b == 0, l, k) < remaining)

    def restore(index):
        # Undo the stable removal of i, then j for a merge.
        index = index + ((a != 2) & (index >= i))
        return index + ((a == 0) & (index >= j))

    u = torch.where(b == 2, k, restore(k))
    v = torch.where(b == 0, restore(l), l)

    def remove(index):
        return index - ((b != 2) & (index > u)).long() - ((b == 0) & (index > v)).long()

    before = torch.stack((b, u, v), 1)
    after = torch.stack((a, torch.where(a == 2, i, remove(i)),
                        torch.where(a == 0, remove(j), j)), 1)
    return independent, before, after


def _tensor_swaps(trace, positions, chunk):
    """Return row, time and alternative scores. None requests exact sparse fallback."""
    pairs = [(i, j) for i, times in enumerate(positions) for j in times]
    if not pairs:
        return []
    rows, times = torch.tensor(pairs, device=trace.runner.device).unbind(1)
    state, first, second = trace.adjacent(rows, times)
    independent, before, after = _reverse_actions(state.counts, first, second)
    # A disjoint pair commutes up to the ordering of the appended lineages.
    # Mutations commute with lineage edits iff both swapped actions are legal.
    # Dense policy masks below reject any blocked merge or ineligible site.
    mid = state.step(*before.unbind(1), independent)
    if mid.overflow.any():
        # A split moved before a merge may need one more lineage slot.
        return None
    # A final merge may finish the history early when moved before a split
    # on already-resolved material. Terminal states have no breakpoint bins,
    # so exclude them before scoring a physical link with zero bin width.
    active = ((mid.bits != 0) & (mid.bits != state.obs.full)).any((1, 2))
    keep = (independent & active).nonzero().flatten()
    if not len(keep):
        return []

    def scores(s, actions):
        fields = (s.left, s.right, s.bits, s.counts, s.pending, s.overflow)
        pieces = []
        for start in range(0, len(keep), chunk):
            idx = keep[start:start+chunk]
            q, k, _ = trace.score_chunk(actions[idx], *(x[idx] for x in fields), need_value=False)
            pieces.append(torch.stack((q, k), 1))
        return torch.cat(pieces)

    q, k = (scores(state, before) + scores(mid, after)).unbind(1)
    legal = (~q.isneginf()).nonzero().flatten()
    selected = keep[legal]
    return rows[selected], times[selected], q[legal], k[legal]


def _sparse_swaps(model, paths, positions, chunk, q):
    rows, times, masses = [], [], []
    states, columns, widths = [], [], []
    for i, (path, choices) in enumerate(zip(paths, positions, strict=True)):
        if not len(choices):
            continue
        s = State.initial(path.obs, snp_bins=model.snp_bins)
        t = 0
        for j in choices:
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
        return []
    alt = []
    for start in range(0, len(states), chunk):
        lp, _ = model(states[start:start+chunk])
        col = torch.as_tensor(columns[start:start+chunk], device=q.device)
        alt.append(lp.gather(1, col[:, None]).squeeze(1))
    alt_q = (torch.cat(alt) - q.new_tensor(widths)).reshape(-1, 2).sum(1)
    return (torch.as_tensor(rows, device=q.device), torch.as_tensor(times, device=q.device),
            alt_q, q.new_tensor(masses))


def conditional_loss(model, paths, q, k, *, pairs, chunk, rng, trace=None):
    """Mean KL over legal swaps, reusing the pre-action tensor traces when available."""
    # Sample once in trajectory order, including when a tensor trace overflows.
    positions = []
    for path in paths:
        n = path.size - 1
        positions.append(range(n) if n <= pairs else sorted(rng.choice(n, pairs, replace=False).tolist()))

    def score(part, start, stop):
        if part is not None:
            if part.runner.model is not model or tuple(paths[start:stop]) != part.paths:
                raise ValueError("Conditional trace and paths differ")
            swapped = _tensor_swaps(part, positions[start:stop], chunk)
            if swapped is not None:
                return swapped
        return _sparse_swaps(model, paths[start:stop], positions[start:stop], chunk, q)

    boundary = len(trace.paths) if trace is not None else len(paths)
    groups = [(trace, 0, boundary)]
    if boundary < len(paths):
        groups.append((trace.replay, boundary, len(paths)))
    losses = []
    for part, start, stop in groups:
        swapped = score(part, start, stop)
        if not swapped:
            continue
        i, j, alt_q, alt_k = swapped
        i = i + start
        log_q = torch.stack((q[i, j] + q[i, j+1], alt_q), dim=1)
        log_k = torch.stack((k[i, j] + k[i, j+1], alt_k), dim=1)
        losses.append(pair_kl(log_k, log_q))
    if not losses or not sum(map(len, losses)):
        return q.new_zeros(()), 0
    values = torch.cat(losses)
    return values.mean(), len(values)
