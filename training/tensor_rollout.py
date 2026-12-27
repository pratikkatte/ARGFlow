"""Batched Hudson rollouts with reusable CUDA graphs and bounded state traces."""
import numpy as np
import torch
from torch.nn import functional as F

from environment import Action
from environment.batched import BatchedState
from likelihood.history import Episode
from policy.batched import FeatureBuilder
from policy.dense import DensePolicy


# Last-resort capacity for compact CUDA training. Only allocate on a second
# overflow. Keep pair-feature scratch near the 24 x 64, 2048-visit footprint.
_OVERFLOW_SHAPE = (32, 128)
_OVERFLOW_CHUNK = 512


def make_runner(model, observations, batch, backend='auto', explore=0, *, wide_shape=(20, 40),
                compact_traces=False, trace_budget_mib=1280, activation_checkpoint_mib=None):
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
                         overflow_shape=_OVERFLOW_SHAPE if compact_traces else None,
                         wide_shape=wide_shape, compiled=backend == 'compiled', compact_traces=compact_traces,
                         trace_budget_mib=trace_budget_mib, activation_checkpoint_mib=activation_checkpoint_mib)


def _fields(state):
    return (state.left, state.right, state.bits, state.counts, state.pending, state.overflow)


def _copy(dst, src):
    for target, value in zip(_fields(dst), _fields(src)):
        target.copy_(value)


class _Snapshots:
    """Save pre-action states in time order, optionally packing active rows in blocks."""
    def __init__(self, runner, state):
        self.blocks = []
        self.rows = self.used = 0
        self.max_rows = runner.trace_depth * runner.batch
        self.buffer = None
        if runner.compact_traces:
            # Stage whole polling windows. Reuse the same space even if one
            # trajectory continues for thousands of steps after its peers.
            window = runner.window
            size = max(window, min(128, runner.trace_depth) // window * window)
            self.buffer = tuple(x.new_empty((size, *x.shape),
                                            dtype=runner.snapshot_dtype if i < 3 else x.dtype)
                                for i, x in enumerate(_fields(state)))

    def save(self, state):
        if self.buffer is None:
            self.blocks.append(tuple(x.clone() for x in _fields(state)))
            return
        for dst, src in zip(self.buffer, _fields(state)):
            dst[self.used].copy_(src)
        self.used += 1

    def pack(self, masks, *, finish=False):
        if self.buffer is None or (not finish and self.used < len(self.buffer[0])):
            return
        # Fresh masks cover all graph slots, including unused replay slots.
        # Selecting in time-major order also removes gaps during expansion.
        valid = masks[-self.used:]
        if isinstance(valid, list):
            valid = torch.stack(valid)
        rows = valid.flatten().nonzero().flatten()
        self.rows += rows.numel()
        if self.rows > self.max_rows:
            return  # The caller will discard this trace and rescore sparsely.
        self.blocks.append(tuple(x[:self.used].flatten(0, 1).index_select(0, rows)
                                 for x in self.buffer))
        self.used = 0

    def fits(self, runner):
        if self.buffer is None:
            return len(self.blocks) <= runner.trace_depth
        return self.rows <= runner.trace_depth * runner.batch

    def fields(self, batch, visits):
        if self.buffer is not None:
            if len(self.blocks) == 1:
                return list(self.blocks[0])
            return [torch.cat(xs) for xs in zip(*self.blocks)]
        return [torch.stack(xs)[:, :batch].flatten(0, 1).index_select(0, visits)
                for xs in zip(*self.blocks)]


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
    """A chain of lazily allocated graphs reading the same live model weights."""
    window = 8

    def __init__(self, model, obs, batch, K=14, S=16, *, grow=False, compiled=False, wide_shape=(20, 40),
                 overflow_shape=None,
                 compact_traces=False, trace_budget_mib=1280, activation_checkpoint_mib=None):
        self.model, self.obs, self.batch = model, obs, batch
        self.grow, self.wide = grow, None
        self.wide_shape, self.overflow_shape = wide_shape, overflow_shape
        self.standard = None
        self.compiled = compiled
        self.compact_traces = compact_traces
        self.trace_budget_mib = trace_budget_mib
        self.activation_checkpoint_mib = activation_checkpoint_mib
        # Only stored coordinates and descendant masks can be narrowed.
        # The live transition and feature computations always use int64.
        fits_short = max(obs.length, obs.full) <= torch.iinfo(torch.int16).max
        self.snapshot_dtype = torch.int16 if compact_traces and fits_short else torch.int64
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
        state_bytes = (3 * self.state.left.numel() * self.snapshot_dtype.itemsize
                       + sum(x.nbytes for x in _fields(self.state)[3:]))
        budget = min(trace_budget_mib << 20, 256 << 20)
        if device.type == 'cuda':
            total = torch.cuda.get_device_properties(device).total_memory
            budget = min(trace_budget_mib << 20, total // (4 if compact_traces else 48))
            # Reserve space for replay, transient feature tensors and backward.
            self.activation_limit = (min(16 << 30, total // 4) if activation_checkpoint_mib is None
                                     else min(activation_checkpoint_mib << 20, total * 2 // 3))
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
        # Overflowed rows are frozen. Other rows can still finish on CUDA.
        if self.standard is not None:
            running = running & ~nxt.overflow
        return record.masked_fill(~active[:, None], 0.), active, running.any()

    def _prepare(self):
        if self.device.type == 'cuda' and self.graph is None:
            self.graph, self.outputs = _capture(self.device, self._advance, self.compiled)
        self.bad.zero_()

    def _wider_runner(self):
        # Long fits reuse the compiled wide graph after its first overflow.
        if self.wide is None:
            _, K, S = self.state.bits.shape
            # The first expansion uses the configured shape. The optional
            # second one is reserved for batches that exceed that shape.
            k, s = self.wide_shape or self.overflow_shape
            k, s = max(K, k), max(S, s)
            extra = self.overflow_shape if self.wide_shape else None
            if extra and (k > extra[0] or s > extra[1] or (k, s) == extra):
                extra = None
            self.wide = TensorRollout(self.model, self.obs, self.batch, k, s,
                                      grow=bool(extra), wide_shape=None, overflow_shape=extra,
                                      compiled=self.compact_traces and self.compiled,
                                      compact_traces=self.compact_traces,
                                      trace_budget_mib=self.trace_budget_mib,
                                      activation_checkpoint_mib=self.activation_checkpoint_mib)
            if self.wide_shape is None:
                self.wide.standard = self
        return self.wide

    def _expand(self, history, masks, states):
        """Retry just the frozen transitions, retaining every draw in the window."""
        _, K, S = self.state.bits.shape
        wide = self._wider_runner()
        wide._prepare()
        _, k, s = wide.state.bits.shape

        def pad(fields):
            return (*(F.pad(x, (0, s-S, 0, k-K)) for x in fields[:3]), *fields[3:])

        if states is not None:
            if states.fits(wide):
                expanded = _Snapshots(wide, wide.state)
                expanded.rows = states.rows
                expanded.blocks = [pad(fields) for fields in states.blocks]
                states = expanded
            else:
                states = None
        # A prior expansion can leave gaps in a row's history. Retry the
        # last recorded jump, even when it froze mid-window more than once.
        fields = pad(_fields(self.state))
        state = BatchedState(*fields[:-1], torch.zeros_like(self.state.overflow), self.obs)
        valid = torch.stack(masks)
        last = len(masks) - 1 - valid.flip(0).to(torch.int8).argmax(0)
        actions = torch.stack(history)[last, self.rows, :3].long()
        _copy(wide.state, state.step(*actions.unbind(1), self.state.overflow))
        return wide, states

    def _window(self, n, generator, states, history, masks):
        noise = self.noise.new_empty((n, *self.noise.shape)).exponential_().log_()
        links = torch.randint(1 << 62, (n, 2, self.batch), device=self.device, generator=generator)
        for t in range(n):
            if states is not None:
                states.save(self.state)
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
        states = _Snapshots(self, self.state) if scores is not None and self.trace_depth else None
        for start in range(0, cap, self.window):
            n = min(cap-start, self.window)
            if not runner.compact_traces and start+n > runner.trace_depth:
                states = None
            running, overflow, bad = runner._window(n, generator, states, history, masks)
            if bad:
                raise ArithmeticError('Invalid tensor rollout support, reward, link draw or terminal state')
            if states is not None and runner.compact_traces:
                states.pack(masks, finish=(overflow and runner.grow) or not running or start+n == cap)
                if not states.fits(runner):
                    states = None
            if overflow and runner.grow and start+n < cap:
                runner, states = runner._expand(history, masks, states)
                continue
            if not running or (overflow and (runner.standard is None or states is None)):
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
        sparse_rows = []
        if overflow and not running and runner.standard is not None and states is not None:
            # Keep completed rows and the replay tail on device even if a
            # single path exceeds the largest graph. Frozen prefixes already
            # include their selected (but unrepresentable) last transition.
            sparse_rows = runner.state.overflow[:batch].nonzero().flatten().tolist()
            self._finish_sparse(episodes, sparse_rows, rng, cap)
        elif overflow or running:
            # Overflowed rows freeze immediately after recording the triggering
            # jump. Resume every path from its own exact prefix, never redraw it.
            from .paths import rollout
            del states, history, masks, records, valid
            return rollout(self.model, [self.obs]*batch, rng, cap, _prefix=episodes)
        if states is not None:
            scores.trace = TensorTrace(runner, episodes, states, records, valid, sparse_rows)
        if clock_rates is not None and not sparse_rows:
            # A sparse continuation lacks a complete device clock. Only
            # export rates when every action was generated by the graph.
            clock_rates.extend(row[:length, 5].tolist() for row, length in zip(rows, lengths))
        return episodes

    def _finish_sparse(self, episodes, rows, rng, cap):
        from .paths import CapExceeded, rollout
        try:
            completed = rollout(self.model, [self.obs]*len(rows), rng, cap,
                                _prefix=[episodes[i] for i in rows])
        except CapExceeded as exc:
            # Keep the failure report in the original batch's row numbering.
            actions = [p.actions for p in episodes]
            for i, path in zip(rows, exc.details['actions']):
                actions[i] = [Action(*a) for a in path]
            active = [rows[i] for i in exc.details['active']]
            raise CapExceeded([self.obs]*len(episodes), active, actions, cap) from exc
        for i, path in zip(rows, completed):
            episodes[i] = path

    @torch.no_grad()
    def replay_trace(self, paths):
        """Reconstruct saved jumps without sampling or reusing old policy scores."""
        depth = max(p.size for p in paths)
        rows = sum(p.size for p in paths) if self.compact_traces else depth * self.batch
        if (len(paths) > self.batch or rows > self.trace_depth * self.batch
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
        valid = records[:, :, 0] >= 0
        states = _Snapshots(runner, self.state)
        for t, row in enumerate(records, 1):
            states.save(self.state)
            self.actions.copy_(row)
            if runner.standard is not None:
                # Only the prefix fits. Leave the rest for the sparse validator.
                valid[t-1].logical_and_(~self.state.overflow)
                self.actions.masked_fill_(self.state.overflow[:, None], -1)
            if self.graph is None:
                self._advance()
            else:
                self.graph.replay()
            if runner.compact_traces:
                states.pack(valid[:t], finish=t == depth)
        s = self.state
        unfinished = ((s.bits != 0) & (s.bits != s.obs.full)).any((1, 2)) | s.pending.any(1)
        invalid = self.bad | (unfinished & ~s.overflow).any()
        overflow, invalid = torch.stack((s.overflow.any(), invalid)).tolist()
        if overflow and runner.grow:
            del states
            return runner._wider_runner().replay_trace(paths)
        if invalid or (overflow and runner.standard is None):
            # Let the sparse validator handle unrepresentable or malformed paths.
            return None
        sparse_rows = s.overflow.nonzero().flatten().tolist() if overflow else ()
        return TensorTrace(runner, paths, states, records, valid, sparse_rows)


class TensorTrace:
    """Rebuild selected probabilities in batches of visited pre-action states."""
    def __init__(self, runner, paths, states, records, valid, sparse_rows=()):
        self.runner, self.paths = runner, tuple(paths)
        self.sparse_rows = tuple(sparse_rows)
        visits = valid.flatten().nonzero().flatten()
        self.actions = records.flatten(0, 1).index_select(0, visits)[:, :3].long()
        self.fields = states.fields(len(paths), visits)
        # Scatter by trajectory depth, omitting any gap during buffer growth.
        depth = torch.arange(max(p.size for p in paths), device=valid.device)
        self.valid = depth[:, None] < valid.sum(0)
        positions = (valid.cumsum(0)-1)*len(paths) + torch.arange(len(paths), device=valid.device)
        self.indices = positions.flatten().index_select(0, visits)

    def pair_inputs(self, rows, times):
        """Gather pre-action states and both physical actions at selected depths."""
        # Rows frozen during graph expansion can resume out of order. Invert
        # the same depth mapping used for rescoring, including replay traces.
        visits = self.indices.new_empty(self.valid.numel())
        visits.scatter_(0, self.indices, torch.arange(len(self.indices), device=visits.device))
        offsets = times * len(self.paths) + rows
        first = visits[offsets]
        second = visits[offsets + len(self.paths)]
        fields = [x.index_select(0, first) for x in self.fields]
        state = BatchedState(*(x.long() for x in fields[:3]), *fields[3:], self.runner.obs)
        return state, self.actions[first], self.actions[second]

    def _score(self, actions, *fields, need_value=True, runner=None):
        r = self.runner if runner is None else runner
        state = BatchedState(*(x.long() for x in fields[:3]), *fields[3:], r.obs)
        f = r.builder(state)
        lp, v = r.policy(f, need_value=need_value)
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

    def score_chunks(self, actions, fields, chunk, *, need_value=True, runner=None):
        """Score physical actions with the same memory bound for both orders."""
        r = self.runner if runner is None else runner
        if r.standard is not None:
            chunk = min(chunk, _OVERFLOW_CHUNK)
        for start in range(0, len(actions), chunk):
            sl = slice(start, start+chunk)
            args = (actions[sl], *(x[sl] for x in fields))
            if r.device.type == 'cuda' and torch.cuda.memory_allocated(r.device) > r.activation_limit:
                from torch.utils.checkpoint import checkpoint
                yield checkpoint(self._score, *args, need_value=need_value, runner=r, use_reentrant=False)
            else:
                yield self._score(*args, need_value=need_value, runner=r)

    def _score_visits(self, chunk):
        """Use large pair features only for visits that need the extra slots."""
        r = self.runner
        if r.standard is None:
            return self.indices, self.score_chunks(self.actions, self.fields, chunk)
        _, K, S = r.standard.state.bits.shape
        bits, counts = self.fields[2:4]
        # Occupied lineages and their intervals are contiguous prefixes.
        large = counts > K
        if S < bits.shape[2]:
            large |= (bits[:, :, S] != 0).any(1)
        small_ids, large_ids = (~large).nonzero().flatten(), large.nonzero().flatten()

        def pieces():
            for runner, ids in ((r.standard, small_ids), (r, large_ids)):
                if not len(ids):
                    continue
                _, k, s = runner.state.bits.shape
                fields = [x[:, :k, :s] if i < 3 else x for i, x in enumerate(self.fields)]
                for offset in range(0, len(ids), chunk):
                    rows = ids[offset:offset+chunk]
                    selected = [x.index_select(0, rows) for x in fields]
                    yield from self.score_chunks(self.actions.index_select(0, rows), selected,
                                                 chunk, runner=runner)

        return self.indices.index_select(0, torch.cat((small_ids, large_ids))), pieces()

    def rescore(self, batch, chunk, *, traces=None):
        from .paths import rescore
        r = self.runner
        if tuple(batch[:len(self.paths)]) != self.paths:
            raise ValueError('Tensor trace and training paths differ')
        if traces is not None:
            traces.append(self)
        indices, pieces = self._score_visits(chunk)
        def restore(xs):
            values = torch.cat(xs)
            return values.new_zeros(self.valid.numel()).scatter(0, indices, values).view_as(self.valid).T
        q, k, v = map(restore, zip(*pieces))
        mask = self.valid.T
        if self.sparse_rows:
            # Replace every score of each incomplete row. index_copy also
            # removes its prefix from the dense gradient, avoiding double count.
            rows = self.indices.new_tensor(self.sparse_rows)
            paths = [self.paths[i] for i in self.sparse_rows]
            sparse = rescore(r.model, paths, chunk=min(chunk, _OVERFLOW_CHUNK))
            def replace_rows(x, y):
                return x.index_copy(0, rows, F.pad(y, (0, x.shape[1]-y.shape[1])))
            q, k, v, mask = map(replace_rows, (q, k, v, mask), sparse[:4])
        if not torch.allclose(k.sum(1), k.new_tensor([p.log_reward for p in self.paths]),
                              rtol=1e-10, atol=1e-9):
            raise ValueError('Inconsistent tensor trajectory reward')
        tail = batch[len(self.paths):]
        labels = {r.obs: 0}
        groups = torch.tensor([labels.setdefault(p.obs, len(labels)) for p in batch], device=r.device)
        if tail:
            replay = (r.standard or r).replay_trace(tail)
            if replay is None:
                tq, tk, tv, tm, _, _ = rescore(r.model, tail, chunk=chunk)
            else:
                tq, tk, tv, tm, _, _ = replay.rescore(tail, chunk, traces=traces)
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
