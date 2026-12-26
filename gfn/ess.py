"""A score surrogate for the second moment of trajectory importance weights."""
import torch


def _dispersion(logw, groups):
    """Half log mean exp(2 logw) minus mean logw, per observation and horizon.

    The gradient for a group is the squared-weight softmax minus uniform.
    We average groups in proportion to their number of comparable trajectories.
    Group IDs from rescore are assigned in order of first appearance.
    """
    ids = groups[:, None].expand_as(logw)
    zeros = torch.zeros_like(logw)
    sizes = zeros.scatter_add(0, ids, torch.ones_like(logw))[groups]
    peak = zeros.fill_(-torch.inf).scatter_reduce_(0, ids, logw.detach(), reduce='amax')
    shifted = logw - peak[groups]
    total = torch.zeros_like(logw).scatter_add(0, ids, (2 * shifted).exp())[groups]
    penalty = 0.5 * (total / sizes).log() - shifted
    active = sizes > 1
    return (penalty * active).sum(0) / active.sum(0).clamp_min(1)


def ess_loss(q, k, v, valid, groups, n_policy, prefix_mix=0.):
    """Compare fresh draws only. Replay and base-proposal rows follow them.

    At fixed paths the derivative w.r.t. log q_i is 1/n - w_i²/sum(w²).
    The first term is a zero-mean score baseline. The second estimates the
    derivative of log E_q[(K/q)²], up to finite-batch normalization bias.
    Gradients go only to policy scores. At earlier horizons the unobserved
    suffix mass is approximated by the detached successor log flow.
    """
    if n_policy < 2:
        return q[:0].sum()
    mask = valid[:n_policy]
    log_ratio = (k[:n_policy].detach().double() - q[:n_policy].double()).masked_fill(~mask, 0.)
    full = log_ratio.sum(dim=1, keepdim=True)
    if not prefix_mix:
        return _dispersion(full, groups[:n_policy])[0]
    # Prefixes ending after termination retain their exact terminal ratio.
    flow = v[:n_policy].detach().double().masked_fill(~mask, 0.)
    successor = torch.cat((flow[:, 1:], torch.zeros_like(full)), dim=1)
    cumulative = log_ratio.cumsum(dim=1) + successor
    steps = [min(t, mask.shape[1])-1 for t in (1, 4, 8, 16)]
    losses = _dispersion(torch.cat((full, cumulative[:, steps]), dim=1), groups[:n_policy])
    return (1 - prefix_mix) * losses[0] + prefix_mix * losses[1:].mean()
