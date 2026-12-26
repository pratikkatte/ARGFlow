"""Batched Hudson rollouts with reusable CUDA graphs and bounded state traces."""
import numpy as np
import torch
from torch.nn import functional as F

from environment import Action
from environment.batched import BatchedState
from likelihood.history import Episode
from policy.batched import FeatureBuilder
from policy.dense import DensePolicy


def make_runner(model, observations, batch, backend='auto', explore=0):
    """Select the tensor path only when the whole batch shares a representation."""
    device = next(model.parameters()).device
    obs = observations[0]
    if backend == 'sparse' or device.type != 'cuda':
        return None
    supported = (len(observations) == 1 and not explore and obs.n <= 16
                 and obs.m <= 64 and obs.length <= 2**31 and batch <= 512)
    if not supported:
        if backend in ('tensor', 'compiled'):
            raise ValueError('Tensor rollout needs one observation, <=16 haplotypes, <=64 sites, '
                             'length <=2**31, batch <=512 and explore=0')
        return None
    if backend == 'auto' and batch < 32:
        return None
    return TensorRollout(model, obs, batch, K=max(obs.n+4, 14), grow=True,
                         compiled=backend == 'compiled')


def _fields(state):
    return (state.left, state.right, state.bits, state.counts, state.pending, state.overflow)


def _copy(dst, src):
    for target, value in zip(_fields(dst), _fields(src)):
        target.copy_(value)


def _capture(device, advance, compiled):
    # Warm-up has no random draws. Reset all inputs before the first replay.
    if compiled:
        advance = torch.compile(advance, dynamic=False, fullgraph=True)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            advance()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = advance()
    return graph, outputs


class TensorRollout:
    """A narrow graph and an optional wider one, both reading live model weights."""
    window = 8

    def __init__(self, model, obs, batch, K=14, S=16, *, grow=False, compiled=False):
        self.model, self.obs, self.batch = model, obs, batch
        self.grow, self.wide = grow, None
        self.compiled = compiled
        device = self.device = next(model.parameters()).device
        self.builder = FeatureBuilder(obs, device, K, pair_features=model.pair_features)
        self.policy = DensePolicy(model, obs, device, K)
        self.initial = BatchedState.initial(obs, batch, device, K, S)
        self.state = BatchedState.initial(obs, batch, device, K, S)
        self.rows = torch.arange(batch, device=device)
        self.P = len(self.policy.left)
        self.M_start = self.P + self.policy.n_bins*K
        self.noise = torch.zeros((batch, self.M_start+obs.m), device=device, dtype=torch.float64)
        self.random_links = torch.zeros((2, batch), device=device, dtype=torch.int64)
        self.rates = torch.tensor([1., obs.rho, obs.kappa], device=device, dtype=torch.float64).log()
        self.bad = torch.zeros((), device=device, dtype=torch.bool)
        self.graph = None
        self.replay = None
        self.menu_rows = 0
        # Bound saved pre-action states even when one unusually long path
        # keeps the whole padded batch alive. Sparse replay needs only actions.
        state_bytes = sum(x.nbytes for x in _fields(self.state))
        budget = 256 << 20
        if device.type == 'cuda':
            total = torch.cuda.get_device_properties(device).total_memory
            budget = min(1280 << 20, total // 48)
            self.activation_limit = min(16 << 30, total // 4)
        self.trace_depth = budget // state_bytes

    def _advance(self):
        state = self.state
        f = self.builder(state)
        lp, _ = self.policy(f, need_value=False)
        rows = self.rows
        active = f.active
        # Check the entire legal support, including interior padding holes.
        valid_bins = self.policy.valid_bins(f).flatten(1)
        support = torch.cat((f.compatible, valid_bins, f.eligible), 1)
        invalid = (lp.isfinite() != support).any(1) | (lp.isnan().any(1))
        invalid |= (lp.exp().sum(1) - active.double()).abs() > 1.e-10
        col = (lp - self.noise).argmax(1)
        coal, mut = col < self.P, col >= self.M_start
        split = ~(coal | mut)
        kind = split.long() + 2*mut.long()
        pair = col.clamp_max(self.P-1)
        n_bins = self.policy.n_bins
        line = ((col-self.P)//n_bins).clamp(0, self.policy.K-1)
        lo, hi = self.policy.selected_bounds(f.first_link[rows, line], f.links[rows, line],
                                              (col-self.P) % n_bins)
        width = torch.where(split, hi-lo, 1).clamp_min(1)

        # Exact discrete uniformity, independent of the Gumbel stream. Reject
        # the incomplete residue class instead of rounding a floating draw.
        first, second = self.random_links.unbind()
        reject = (1 << 62) % width
        draw = torch.where(first < reject, second, first)
        invalid |= active & (draw < reject)
        link = lo + draw % width
        i = torch.where(coal, self.policy.left[pair], torch.where(mut, col-self.M_start, line))
        j = torch.where(coal, self.policy.right[pair], torch.where(mut, -1, link))
        weight = self.rates[kind] - f.rate.log()
        behavior = lp[rows, col] - width.double().log()
        invalid |= active & ~(weight.isfinite() & behavior.isfinite())
        nxt = state.step(kind, i, j, active)
        running = ((nxt.bits != 0) & (nxt.bits != self.obs.full)).any((1, 2))
        self.bad.logical_or_((invalid | (~running & nxt.pending.any(1))).any())
        _copy(state, nxt)
        record = torch.stack((kind, i, j, weight, behavior, f.rate), 1)
        return record.masked_fill(~active[:, None], 0.), active, running.any()

    def _prepare(self):
        if self.device.type == 'cuda' and self.graph is None:
            self.graph, self.outputs = _capture(self.device, self._advance, self.compiled)
        self.bad.zero_()

    def _wider_runner(self):
        # Pay for the larger buffers only on demand. Occasional overflows
        # should not trigger a second full policy compilation.
        if self.wide is None:
            _, K, S = self.state.bits.shape
            self.wide = TensorRollout(self.model, self.obs, self.batch, max(K, 20), max(S, 40))
        return self.wide

    def _expand(self, history, masks, states):
        """Retry just the frozen transitions, retaining every draw in the window."""
        _, K, S = self.state.bits.shape
        wide = self._wider_runner()
        wide._prepare()
        _, k, s = wide.state.bits.shape

        def pad(fields):
            return (*(F.pad(x, (0, s-S, 0, k-K)) for x in fields[:3]), *fields[3:])

        if len(history) > wide.trace_depth:
            states = None
        if states is not None:
            for t, fields in enumerate(states):
                states[t] = pad(fields)
        # Before this single expansion all masks are contiguous prefixes.
        # Each frozen row retains the state just before its own last jump.
        fields = pad(_fields(self.state))
        state = BatchedState(*fields[:-1], torch.zeros_like(self.state.overflow), self.obs)
        last = torch.stack(masks).sum(0).clamp_min(1)-1
        actions = torch.stack(history)[last, self.rows, :3].long()
        _copy(wide.state, state.step(*actions.unbind(1), self.state.overflow))
        return wide, states

    def _window(self, n, generator, states, history, masks):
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
        return torch.stack((running, self.state.overflow.any(), self.bad)).tolist()

    @torch.no_grad()
    def draw(self, batch, rng, cap, scores=None, *, clock_rates=None):
        """Return episodes after a bulk download. Poll completion once per window."""
        if not 0 < batch <= self.batch or cap < 1:
            raise ValueError('Invalid tensor rollout batch or cap')
        self._prepare()
        _copy(self.state, self.initial)
        # Replay can reduce the fresh batch without requiring a second graph.
        self.state.bits[batch:].zero_()
        self.state.right[batch:].zero_()
        self.state.pending[batch:].zero_()
        runner = self
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(rng.integers(1 << 63)))
        history, masks = [], []
        states = [] if scores is not None else None
        for start in range(0, cap, self.window):
            n = min(cap-start, self.window)
            if start+n > runner.trace_depth:
                states = None
            running, overflow, bad = runner._window(n, generator, states, history, masks)
            if bad:
                raise ArithmeticError('Invalid tensor rollout support, reward, link draw or terminal state')
            if overflow and runner.grow and start+n < cap:
                runner, states = runner._expand(history, masks, states)
                continue
            if overflow or not running:
                break
        records = torch.stack(history)[:, :batch]
        valid = torch.stack(masks)[:, :batch]
        rows = records.transpose(0, 1).contiguous().cpu().numpy()
        if runner is not self:
            # Frozen rows can have a gap before continuing on the wider graph.
            rows = [row[mask] for row, mask in zip(rows, valid.T.cpu().numpy())]
            lengths = list(map(len, rows))
        else:
            lengths = valid.sum(0).tolist()
        self.menu_rows = sum(lengths)
        episodes = []
        for row, length in zip(rows, lengths):
            actions = tuple(Action('CRM'[int(k)], int(i), int(j)) for k, i, j in row[:length, :3])
            reward, behavior = row[:length, 3:5].sum(0)
            episodes.append(Episode(self.obs, actions, float(reward), float(behavior)))
        if overflow or running:
            # Overflowed rows freeze immediately after recording the triggering
            # jump. Resume every path from its own exact prefix, never redraw it.
            from .paths import rollout
            return rollout(self.model, [self.obs]*batch, rng, cap, _prefix=episodes)
        if states is not None:
            scores.trace = TensorTrace(runner, episodes, states, records, valid)
        if clock_rates is not None:
            # A sparse continuation lacks a complete device clock. Only
            # export rates when every action was generated by the graph.
            clock_rates.extend(row[:length, 5].tolist() for row, length in zip(rows, lengths))
        return episodes

    @torch.no_grad()
    def replay_trace(self, paths):
        """Reconstruct saved jumps without sampling or reusing old policy scores."""
        depth = max(p.size for p in paths)
        if (len(paths) > self.batch or depth > self.trace_depth
                or any(p.obs != self.obs or not p.size for p in paths)):
            return None
        if self.replay is None or len(self.replay.actions) != len(paths):
            self.replay = _ReplaySteps(self, len(paths))
        return self.replay.trace(self, paths, depth)


class _ReplaySteps:
    """One transition graph for a batch of recorded actions, with no neural calls."""
    def __init__(self, runner, batch):
        device = runner.device
        K, S = runner.state.bits.shape[1:]
        self.state = BatchedState.initial(runner.obs, batch, device, K, S)
        self.actions = torch.full((batch, 3), -1, device=device, dtype=torch.long)
        self.bad = torch.zeros((), device=device, dtype=torch.bool)
        self.graph = None
        if device.type == 'cuda':
            self.graph, _ = _capture(device, self._advance, runner.compiled)

    def _advance(self):
        state = self.state
        kind, i, j = self.actions.unbind(1)
        # Check indices before stepping. Legal pair and mutation support are
        # checked by the masked policy during differentiable rescoring.
        line = i.clamp(0, state.bits.shape[1]-1)[:, None]
        first = state.left[:, :, 0].gather(1, line).flatten()
        last = state.right.amax(-1).gather(1, line).flatten()
        terminal = ((state.bits == 0) | (state.bits == state.obs.full)).all((1, 2))
        bad = ((kind >= 0) & terminal
               | (kind == 0) & ((i < 0) | (i >= j) | (j >= state.counts))
               | (kind == 1) & ((i < 0) | (i >= state.counts) | (j <= first) | (j >= last))
               | (kind == 2) & ((i < 0) | (i >= state.obs.m) | (j != -1)))
        self.bad.logical_or_(bad.any())
        _copy(state, state.step(kind, i, j, (kind >= 0) & ~bad))

    def trace(self, runner, paths, depth):
        # Transfer all exact links and ordered pairs at once. The sentinel
        # freezes completed rows while the remaining paths continue.
        actions = np.full((depth, len(paths), 3), -1, dtype=np.int64)
        kinds = {'C': 0, 'M': 2}
        if runner.obs.rho:
            kinds['R'] = 1
        for b, p in enumerate(paths):
            if any(type(a) is not Action or a.stop != -1 or a.kind not in kinds
                   or type(a.i) is not int or type(a.j) is not int
                   or not 0 <= a.i < (1 << 31) or not -1 <= a.j < (1 << 31)
                   for a in p.actions):
                return None
            actions[:p.size, b] = [(kinds[a.kind], a.i, a.j) for a in p.actions]
        records = torch.from_numpy(actions).to(runner.device, non_blocking=True)
        for dst, src in zip(_fields(self.state), _fields(runner.initial)):
            dst.copy_(src[:len(paths)])
        self.bad.zero_()
        states = []
        for row in records:
            states.append(tuple(x.clone() for x in _fields(self.state)))
            self.actions.copy_(row)
            if self.graph is None:
                self._advance()
            else:
                self.graph.replay()
        s = self.state
        unfinished = ((s.bits != 0) & (s.bits != s.obs.full)).any() | s.pending.any()
        overflow, invalid = torch.stack((s.overflow.any(), self.bad | unfinished)).tolist()
        if overflow and runner.grow:
            return runner._wider_runner().replay_trace(paths)
        if invalid or overflow:
            # Let the sparse validator handle unrepresentable or malformed paths.
            return None
        return TensorTrace(runner, paths, states, records, records[:, :, 0] >= 0)


class TensorTrace:
    """Rebuild selected probabilities in batches of visited pre-action states."""
    def __init__(self, runner, paths, states, records, valid):
        self.runner, self.paths = runner, tuple(paths)
        visits = valid.flatten().nonzero().flatten()
        self.actions = records.flatten(0, 1).index_select(0, visits)[:, :3].long()
        self.fields = [torch.stack(xs)[:, :len(paths)].flatten(0, 1).index_select(0, visits)
                       for xs in zip(*states)]
        # Scatter by trajectory depth, omitting any gap during buffer growth.
        depth = torch.arange(max(p.size for p in paths), device=valid.device)
        self.valid = depth[:, None] < valid.sum(0)
        positions = (valid.cumsum(0)-1)*len(paths) + torch.arange(len(paths), device=valid.device)
        self.indices = positions.flatten().index_select(0, visits)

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
        if r.policy.intervals is None:
            bid = ((j-first+1)*length.clamp_max(8)-1)//length
        else:
            # All replayed R actions store physical links, including those
            # collected with a different partition. Count preceding bins.
            bid = (r.policy.intervals.high <= j[:, None]).sum(1)
            bid = torch.where(kind == 1, bid, 0)
        lo, hi = r.policy.selected_bounds(first, length, bid)
        col = torch.where(kind == 0, pair,
                          torch.where(kind == 1, r.P+r.policy.n_bins*i+bid, r.M_start+i))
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
            replay = r.replay_trace(tail)
            if replay is None:
                tq, tk, tv, tm, _, _ = rescore(r.model, tail, chunk=chunk)
            else:
                tq, tk, tv, tm, _, _ = replay.rescore(tail, chunk)
                if not tq.isfinite().all():
                    raise ValueError('Unsupported action in tensor replay')
            def combine(x, y):
                gap = y.shape[1] - x.shape[1]
                if gap > 0:
                    x = F.pad(x, (0, gap))
                elif gap < 0:
                    y = F.pad(y, (0, -gap))
                return torch.cat((x, y))
            q, k, v, mask = map(combine, (q, k, v, mask), (tq, tk, tv, tm))
        return q, k, v, mask, groups, sum(p.size for p in batch)
