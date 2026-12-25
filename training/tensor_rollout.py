"""Batched Hudson rollouts with fixed-size device buffers and sparse replay."""
import torch
from torch.nn import functional as F

from environment import Action
from environment.batched import BatchedState
from likelihood.history import Episode
from policy.batched import FeatureBuilder
from policy.dense import DensePolicy, breakpoint_bounds


def make_runner(model, observations, batch, backend='auto', explore=0):
    """Select the tensor path only when the whole batch shares a representation."""
    device = next(model.parameters()).device
    obs = observations[0]
    if backend == 'sparse' or device.type != 'cuda':
        return None
    supported = (len(observations) == 1 and not explore and obs.n <= 16
                 and obs.m <= 64 and obs.length <= 2**31 and batch <= 512)
    if not supported:
        if backend == 'tensor':
            raise ValueError('Tensor rollout needs one observation, <=16 haplotypes, <=64 sites, '
                             'length <=2**31, batch <=512 and explore=0')
        return None
    if backend == 'auto' and batch < 32:
        return None
    return TensorRollout(model, obs, batch, K=max(obs.n+4, 14))


def _fields(state):
    return (state.left, state.right, state.bits, state.counts, state.pending, state.overflow)


def _copy(dst, src):
    for target, value in zip(_fields(dst), _fields(src)):
        target.copy_(value)


class TensorRollout:
    """One graph per model and observation. Model weights are read on every replay."""
    window = 8

    def __init__(self, model, obs, batch, K=14, S=16):
        self.model, self.obs, self.batch = model, obs, batch
        device = self.device = next(model.parameters()).device
        self.builder = FeatureBuilder(obs, device, K, S, model.pair_features, model.mutation_base)
        self.policy = DensePolicy(model, obs, device, K)
        self.initial = BatchedState.initial(obs, batch, device, K, S)
        self.state = BatchedState.initial(obs, batch, device, K, S)
        self.rows = torch.arange(batch, device=device)
        self.P = len(self.policy.left)
        self.M_start = self.P + 8*K
        self.noise = torch.zeros((batch, self.M_start+obs.m), device=device, dtype=torch.float64)
        self.random_links = torch.zeros((2, batch), device=device, dtype=torch.int64)
        self.rates = torch.tensor([1., obs.rho, obs.kappa], device=device, dtype=torch.float64).log()
        self.bad = torch.zeros((), device=device, dtype=torch.bool)
        self.graph = None
        self.menu_rows = 0
        # Bound saved pre-action states even when one unusually long path
        # keeps the whole padded batch alive. Sparse replay needs only actions.
        state_bytes = sum(x.nbytes for x in _fields(self.state))
        self.trace_depth = (256 << 20) // state_bytes
        if device.type == 'cuda':
            total = torch.cuda.get_device_properties(device).total_memory
            self.activation_limit = min(4 << 30, total // 3)

    def _advance(self):
        state = self.state
        f = self.builder(state)
        lp, _ = self.policy(f)
        rows = self.rows
        active = f.active
        # Check the entire legal support, including interior padding holes.
        valid_bins = (self.policy.bins < f.links[..., None]).flatten(1)
        support = torch.cat((f.compatible, valid_bins, f.eligible), 1)
        invalid = (lp.isfinite() != support).any(1) | (lp.isnan().any(1))
        invalid |= (lp.exp().sum(1) - active.double()).abs() > 1.e-10
        col = (lp - self.noise).argmax(1)
        coal, mut = col < self.P, col >= self.M_start
        split = ~(coal | mut)
        kind = split.long() + 2*mut.long()
        pair = col.clamp_max(self.P-1)
        line = ((col-self.P)//8).clamp(0, self.policy.K-1)
        lo, hi = breakpoint_bounds(f.links[rows, line], (col-self.P) % 8)
        width = torch.where(split, hi-lo, 1).clamp_min(1)

        # Exact discrete uniformity, independent of the Gumbel stream. Reject
        # the incomplete residue class instead of rounding a floating draw.
        first, second = self.random_links.unbind()
        reject = (1 << 62) % width
        draw = torch.where(first < reject, second, first)
        invalid |= active & (draw < reject)
        link = state.left[rows, line, 0] + 1 + lo + draw % width
        i = torch.where(coal, self.policy.left[pair], torch.where(mut, col-self.M_start, line))
        j = torch.where(coal, self.policy.right[pair], torch.where(mut, -1, link))
        weight = self.rates[kind] - f.rate.log()
        behavior = lp[rows, col] - width.double().log()
        invalid |= active & ~(weight.isfinite() & behavior.isfinite())
        nxt = state.step(kind, i, j, active)
        running = ((nxt.bits != 0) & (nxt.bits != self.obs.full)).any((1, 2))
        self.bad.logical_or_((invalid | (~running & nxt.pending.any(1))).any())
        _copy(state, nxt)
        record = torch.stack((kind, i, j, weight, behavior), 1)
        return record.masked_fill(~active[:, None], 0.), active, running.any()

    def _capture(self):
        # Warm-up has no random draws. Reset all inputs before the first replay.
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._advance()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.outputs = self._advance()
        self.graph = graph

    @torch.no_grad()
    def draw(self, batch, rng, cap, scores=None):
        """Return episodes after a bulk download. Poll completion once per window."""
        if not 0 < batch <= self.batch or cap < 1:
            raise ValueError('Invalid tensor rollout batch or cap')
        if self.device.type == 'cuda' and self.graph is None:
            self._capture()
        _copy(self.state, self.initial)
        # Replay can reduce the fresh batch without requiring a second graph.
        self.state.bits[batch:].zero_()
        self.state.right[batch:].zero_()
        self.state.pending[batch:].zero_()
        self.bad.zero_()
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(rng.integers(1 << 63)))
        history, masks = [], []
        states = [] if scores is not None else None
        for start in range(0, cap, self.window):
            n = min(cap-start, self.window)
            if start+n > self.trace_depth:
                states = None
            noise = self.noise.new_empty((n, *self.noise.shape)).exponential_().log_()
            links = torch.randint(1 << 62, (n, 2, self.batch), device=self.device, generator=generator)
            for t in range(n):
                if states is not None:
                    states.append(tuple(x.clone() for x in _fields(self.state)))
                self.noise.copy_(noise[t])
                self.random_links.copy_(links[t])
                if self.graph is not None:
                    self.graph.replay()
                    record, active, running = self.outputs
                    record, active = record.clone(), active.clone()
                else:
                    record, active, running = self._advance()
                history.append(record)
                masks.append(active)
            running, overflow, bad = torch.stack((running, self.state.overflow.any(), self.bad)).tolist()
            if bad:
                raise ArithmeticError('Invalid tensor rollout support, reward, link draw or terminal state')
            if overflow or not running:
                break
        records = torch.stack(history)[:, :batch]
        valid = torch.stack(masks)[:, :batch]
        rows = records.transpose(0, 1).contiguous().cpu().numpy()
        lengths = valid.sum(0).tolist()
        self.menu_rows = sum(lengths)
        episodes = []
        for row, length in zip(rows, lengths):
            actions = tuple(Action('CRM'[int(k)], int(i), int(j)) for k, i, j in row[:length, :3])
            reward, behavior = row[:length, 3:].sum(0)
            episodes.append(Episode(self.obs, actions, float(reward), float(behavior)))
        if overflow or running:
            # Overflowed rows freeze immediately after recording the triggering
            # jump. Resume every path from its own exact prefix, never redraw it.
            from .paths import rollout
            return rollout(self.model, [self.obs]*batch, rng, cap, _prefix=episodes)
        if states is not None:
            end = max(lengths)
            scores.trace = TensorTrace(self, episodes, states[:end], records[:end], valid[:end])
        return episodes


class TensorTrace:
    """Rebuild selected probabilities in batches of visited pre-action states."""
    def __init__(self, runner, paths, states, records, valid):
        self.runner, self.paths, self.valid = runner, tuple(paths), valid
        self.indices = valid.flatten().nonzero().flatten()
        self.actions = records.flatten(0, 1).index_select(0, self.indices)[:, :3].long()
        self.fields = [torch.stack(xs)[:, :len(paths)].flatten(0, 1).index_select(0, self.indices)
                       for xs in zip(*states)]

    def _score(self, actions, *fields):
        r = self.runner
        state = BatchedState(*fields, r.obs)
        f = r.builder(state)
        lp, v = r.policy(f)
        kind, i, j = actions.unbind(1)
        K = r.policy.K
        # Reconstruct the menu column from the physical jump, independently
        # of the sampled column. Ordered pairs follow triu_indices(K,K,1).
        pair = i*(2*K-i-1)//2 + j-i-1
        line = i.clamp_max(K-1)[:, None]
        length = f.links.gather(1, line).flatten().clamp_min(1)
        first = state.left[:, :, 0].gather(1, line).flatten()+1
        bid = ((j-first+1)*length.clamp_max(8)-1)//length
        lo, hi = breakpoint_bounds(length, bid)
        col = torch.where(kind == 0, pair,
                          torch.where(kind == 1, r.P+8*i+bid, r.M_start+i))
        width = torch.where(kind == 1, hi-lo, 1)
        q = lp.gather(1, col[:, None]).flatten() - width.double().log()
        k = r.rates[kind] - f.rate.log()
        return q, k, v

    def rescore(self, batch, chunk):
        from .paths import rescore
        r = self.runner
        if tuple(batch[:len(self.paths)]) != self.paths:
            raise ValueError('Tensor trace and training paths differ')
        pieces = []
        for start in range(0, len(self.actions), chunk):
            sl = slice(start, start+chunk)
            args = (self.actions[sl], *(x[sl] for x in self.fields))
            if r.device.type == 'cuda' and torch.cuda.memory_allocated(r.device) > r.activation_limit:
                from torch.utils.checkpoint import checkpoint
                pieces.append(checkpoint(self._score, *args, use_reentrant=False))
            else:
                pieces.append(self._score(*args))
        def restore(xs):
            values = torch.cat(xs)
            return values.new_zeros(self.valid.numel()).scatter(0, self.indices, values).view_as(self.valid).T
        q, k, v = map(restore, zip(*pieces))
        mask = self.valid.T
        if not torch.allclose(k.sum(1), k.new_tensor([p.log_reward for p in self.paths]),
                              rtol=1e-10, atol=1e-9):
            raise ValueError('Inconsistent tensor trajectory reward')
        tail = batch[len(self.paths):]
        labels = {r.obs: 0}
        groups = torch.tensor([labels.setdefault(p.obs, len(labels)) for p in batch], device=r.device)
        if tail:
            tq, tk, tv, tm, _, _ = rescore(r.model, tail, chunk=chunk)
            def combine(x, y):
                length = max(x.shape[1], y.shape[1])
                return torch.cat((F.pad(x, (0, length-x.shape[1])), F.pad(y, (0, length-y.shape[1]))))
            q, k, v, mask = map(combine, (q, k, v, mask), (tq, tk, tv, tm))
        return q, k, v, mask, groups, sum(p.size for p in batch)
