"""Static teacher features. Keep every event alternative but score only required conditionals."""
import math
from typing import NamedTuple
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Dataset

from environment import State
from policy import _group_normalize
from policy.features import _upload, pack


class Block(NamedTuple):
    """A consecutive slice of one history. Label and lineage indices are local to each state."""
    max_lines: int
    labels: torch.Tensor
    globals: torch.Tensor
    event_prior: torch.Tensor
    log_width: torch.Tensor
    lines: torch.Tensor
    token_counts: torch.Tensor
    tokens: torch.Tensor
    weight: torch.Tensor
    pairs: torch.Tensor
    extra: torch.Tensor
    cand_prior: torch.Tensor
    snp_features: torch.Tensor
    bin_prior: torch.Tensor

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self[1:])

    def to_cuda(self, device):
        # Reuse the policy's aligned pinned buffer for one asynchronous transfer.
        arrays = [x.contiguous().numpy() for x in self[1:]]
        return Block(self.max_lines, *_upload(arrays, device))


def _block(states, columns, widths, cfg):
    p = pack(states, "cpu", cfg["pair_features"], cfg["mutation_base"], cfg["snp_mix"])
    n = len(states)
    state, kind, left, right = p.candidate.unbind(1)
    candidate, _, slot = p.action.unbind(1)
    selected = torch.arange(n)*p.max_menu + torch.tensor(columns)
    bin_pos = torch.searchsorted(slot.contiguous(), selected)
    if not torch.equal(slot[bin_pos], selected):
        raise ValueError("Teacher action missing from packed menu")
    chosen = candidate[bin_pos]
    event = kind[chosen]
    # q(event | state) still uses all three logits. The two remaining softmaxes
    # are conditioned on the observed event and the observed candidate respectively.
    keep = kind == event[state]
    keep_bin = candidate == chosen[state[candidate]]
    counts = torch.bincount(state[keep], minlength=n)
    nbins = torch.bincount(state[candidate[keep_bin]], minlength=n)
    local_c = keep.cumsum(0)[chosen] - 1 - (counts.cumsum(0) - counts)
    local_b = keep_bin.cumsum(0)[bin_pos] - 1 - (nbins.cumsum(0) - nbins)
    labels = torch.stack((event, p.n_lines, counts, nbins, local_c, local_b), dim=1)
    offsets = (p.n_lines.cumsum(0) - p.n_lines)[state[keep]]
    pairs = torch.stack((left[keep]-offsets, right[keep]-offsets), dim=1)
    return Block(p.max_lines, labels, p.globals, p.event_prior,
                 torch.tensor(widths, dtype=torch.float64).log(), p.lines,
                 torch.bincount(p.owner, minlength=len(p.lines)), p.tokens, p.weight, pairs,
                 p.extra[keep], p.cand_prior[keep], p.snp_features[keep_bin], p.bin_prior[keep_bin])


def prepare(example, chunk, cfg):
    obs, actions = example
    if not cfg["snp_bins"] or cfg["flow"] != "shared" or chunk < 1:
        raise ValueError("Cached S6 supervision requires SNP bins, shared flow and positive chunk")
    state = State.initial(obs, snp_bins=True)
    blocks = []
    for offset in range(0, len(actions), chunk):
        states, columns, widths = [], [], []
        for a in actions[offset:offset+chunk]:
            col, width = state.selection(a)
            states.append(state)
            columns.append(col)
            widths.append(width)
            state = state.step(a)
        blocks.append(_block(states, columns, widths, cfg))
    if not state.terminal:
        raise ValueError("Incomplete simulated history")
    return blocks


class _TeacherDataset(Dataset):
    def __init__(self, rows, chunk, cfg):
        self.rows, self.chunk, self.cfg = rows, chunk, cfg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return prepare(self.rows[index], self.chunk, self.cfg)


def _arrays(blocks):
    # Send ordinary NumPy buffers over the worker pipes. PyTorch's default tensor
    # transfer otherwise requires a writable shared-memory filesystem.
    return [(b.max_lines, *(x.numpy() for x in b[1:])) for b in blocks]


def build_cache(rows, cfg, chunk, device, workers, limit_mib):
    """Pack once, before the first epoch. Use a bounded GPU cache or host storage."""
    gpu = device.type == "cuda"
    # Spawn keeps CUDA state out of workers. Each result is only one trajectory.
    args = dict(multiprocessing_context="spawn", prefetch_factor=1, collate_fn=_arrays) if workers else {}
    loader = DataLoader(_TeacherDataset(rows, chunk, cfg), batch_size=None, num_workers=workers,
                        generator=torch.Generator().manual_seed(0), **args)
    limit = int(limit_mib * 2**20)
    if gpu:
        free, _ = torch.cuda.mem_get_info(device)
        limit = min(limit, free//2) if limit else free//2
    cache, used = [], 0
    for i, blocks in enumerate(loader, 1):
        if workers:
            blocks = [Block(b[0], *(torch.from_numpy(x) for x in b[1:])) for b in blocks]
        size = sum(b.nbytes for b in blocks)
        if limit and used + size > limit:
            raise MemoryError(f"Teacher cache exceeds {limit/2**20:.0f} MiB at history {i}. "
                              "Use --cache cpu for GPU training with host storage, or --cache off.")
        if gpu:
            blocks = [b.to_cuda(device) for b in blocks]
        cache.append(blocks)
        used += size
        if i % 500 == 0 or i == len(rows):
            print(f"Packed {i}/{len(rows)} histories on {device}, {used / 2**20:.1f} MiB", flush=True)
    return cache, used


def chunks(examples, chunk):
    """Do not split optimizer batches when bounding the activation footprint."""
    group, size = [], 0
    for parts in examples:
        for block in parts:
            if size and size + len(block.labels) > chunk:
                yield group
                group, size = [], 0
            group.append(block)
            size += len(block.labels)
    if group:
        yield group


def collate(blocks):
    if len(blocks) == 1:
        return blocks[0]
    return Block(max(b.max_lines for b in blocks),
                 *(torch.cat(xs) for xs in zip(*(b[1:] for b in blocks))))


def _ready(groups, device):
    """Double buffer pageable host cache batches, or use the resident device cache."""
    it = iter(groups)
    first = next(it)
    if first[0].labels.device.type == device.type:
        yield collate(first)
        for blocks in it:
            yield collate(blocks)
        return
    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)

    def stage(group):
        cpu = collate(group)
        with torch.cuda.stream(stream):
            return cpu.to_cuda(device)

    pending = stage(first)
    while pending is not None:
        current.wait_stream(stream)
        ready = pending
        for tensor in ready[1:]:
            tensor.record_stream(current)
        group = next(it, None)
        pending = stage(group) if group else None
        yield ready


def _expand(counts, size):
    # Supplying the known size avoids a device-to-host synchronization.
    return torch.repeat_interleave(counts, output_size=size)


def log_probs(model, b):
    """Return one log probability per demonstrated physical action."""
    event, n_lines, counts, nbins, local_c, local_b = b.labels.unbind(1)
    n, device = len(event), event.device
    rows = torch.arange(n, device=device)
    line_base = n_lines.cumsum(0) - n_lines
    lines = _expand(n_lines, len(b.lines))
    slots = lines*b.max_lines + torch.arange(len(lines), device=device) - line_base[lines]
    states = _expand(counts, len(b.pairs))
    pairs = b.pairs + line_base[states, None]
    candidates = torch.cat((states[:, None], event[states, None], pairs), 1)
    choice_pos = counts.cumsum(0) - counts + local_c
    bin_pos = nbins.cumsum(0) - nbins + local_b
    bin_states = _expand(nbins, len(b.bin_prior))
    p = SimpleNamespace(globals=b.globals, lines=b.lines, tokens=b.tokens,
                        owner=_expand(b.token_counts, len(b.tokens)), weight=b.weight,
                        slots=slots, n_lines=n_lines, max_lines=b.max_lines, extra=b.extra,
                        candidate=candidates)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=model.amp and device.type == "cuda"):
        logits, choices, bins, _ = model._heads(p, need_value=False)
    event_prior = b.event_prior.clone()
    if model.split_scale != 1.:
        event_prior[:, 1] += math.log(model.split_scale)
    pe = (logits.double()+event_prior).log_softmax(1)[rows, event]
    pc = _group_normalize(choices.double()+b.cand_prior, states, n)[choice_pos]
    scores = (bins[choice_pos[bin_states]].float()*b.snp_features).sum(-1)
    pb = _group_normalize(scores.double()+b.bin_prior, bin_states, n)[bin_pos]
    return pe + pc + pb - b.log_width


def cached_loss(model, examples, chunk, *, backward=False):
    device = next(model.parameters()).device
    total = torch.zeros((), device=device, dtype=torch.float64)
    for block in _ready(chunks(examples, chunk), device):
        loss = -log_probs(model, block).sum() / len(examples)
        if backward:
            loss.backward()
        total.add_(loss.detach())
    return total
