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


def conditional_loss(model, paths, q, k, *, pairs, chunk, rng):
    """Mean KL over valid swaps among at most 'pairs' tested positions per path.

    q and k have already been scored for the observed order by the trainer.
    Re-evaluate both jumps of the alternative under the current policy. This
    applies to replay too. The private RNG never changes rollout/replay draws.
    """
    rows, times, masses = [], [], []
    states, columns, widths = [], [], []
    for i, path in enumerate(paths):
        n = path.size - 1
        if n <= 0:
            continue
        positions = range(n) if n <= pairs else sorted(rng.choice(n, pairs, replace=False).tolist())
        s = State.initial(path.obs, snp_bins=model.snp_bins)
        t = 0
        for j in positions:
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
        return q.new_zeros(()), 0
    alt = []
    for start in range(0, len(states), chunk):
        lp, _ = model(states[start:start+chunk])
        col = torch.as_tensor(columns[start:start+chunk], device=q.device)
        alt.append(lp.gather(1, col[:, None]).squeeze(1))
    alt_q = (torch.cat(alt) - q.new_tensor(widths)).reshape(-1, 2).sum(1)
    i = torch.as_tensor(rows, device=q.device)
    j = torch.as_tensor(times, device=q.device)
    log_q = torch.stack((q[i, j] + q[i, j+1], alt_q), dim=1)
    log_k = torch.stack((k[i, j] + k[i, j+1], k.new_tensor(masses)), dim=1)
    return pair_kl(log_k, log_q).mean(), len(rows)
