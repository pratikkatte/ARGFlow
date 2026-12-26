"""Neural policy for the ordered, integrated Hudson jump chain."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .features import N_EXTRA, N_GLOBAL, N_LINE, N_TOKEN, pack


def _mlp(din, hidden, dout):
    return nn.Sequential(nn.Linear(din, hidden), nn.SiLU(), nn.Linear(hidden, dout))


class _Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), _mlp(width, 2*width, width))

    def forward(self, x, keep):
        b, length, width = x.shape
        q, k, v = (self.qkv(self.norm(x))
                   .view(b, length, 3, self.heads, width//self.heads)
                   .permute(2, 0, 3, 1, 4).unbind(0))
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        x = x + self.out(z.transpose(1, 2).reshape(b, length, width))
        return x + self.ff(x)


class Encoder(nn.Module):
    """Sparse interval/site pooling followed by set attention."""
    def __init__(self, width, depth):
        super().__init__()
        heads = 4 if width % 4 == 0 else 1
        self.token = _mlp(N_TOKEN, width, width)
        self.lineage = _mlp(N_LINE+width, 2*width, width)
        self.summary = _mlp(N_GLOBAL, 2*width, width)
        self.blocks = nn.ModuleList(_Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, p):
        b, k = len(p.globals), p.max_lines
        # Accumulate at least in FP32, even with autocast.
        tokens = self.token(p.tokens).float() * p.weight[:, None]
        pooled = tokens.new_zeros(len(p.lines), tokens.shape[1]).index_add_(0, p.owner, tokens)
        h = self.lineage(torch.cat((p.lines, pooled), dim=1))
        padded = h.new_zeros(b*k, h.shape[1]).index_copy_(0, p.slots, h)
        x = torch.cat((self.summary(p.globals)[:, None, :], padded.reshape(b, k, -1)), dim=1)
        keep = torch.arange(k+1, device=h.device)[None, :] <= p.n_lines[:, None]
        for block in self.blocks:
            x = block(x, keep)
        x = self.norm(x)
        return x[:, 0], x[:, 1:].reshape(b*k, -1)[p.slots]


def _group_normalize(logits, group, n):
    """Log-softmax on disjoint groups, avoiding empty-group softmaxes."""
    mx = logits.new_full((n,), -torch.inf)
    mx.scatter_reduce_(0, group, logits.detach(), reduce='amax')
    z = logits - mx[group]
    sums = logits.new_zeros(n).scatter_add_(0, group, z.exp())
    return z - sums[group].log()


class Policy(nn.Module):
    """Predict joint menu log probabilities and residual log continuation.

    A recombination menu entry stands for a bin. Score a specific link by
    subtracting log(action.size) from the corresponding menu log probability.
    """
    def __init__(self, width=32, depth=2, flow='shared', pair_features=True, amp=False,
                 flow_prior=False, mutation_base='unit', split_scale=1., snp_bins=False, snp_mix=0.5):
        super().__init__()
        if flow not in ('shared', 'action_pool', 'detached', 'separate', 'source'):
            raise ValueError("Unknown flow architecture")
        if mutation_base not in ('unit', 'physical'):
            raise ValueError("Unknown mutation base")
        if width < 2 or depth < 1:
            raise ValueError("Use width >= 2 and depth >= 1")
        if not 0 < split_scale < math.inf:
            raise ValueError("split_scale must be finite and positive")
        if not 0 <= snp_mix < 1:
            raise ValueError("snp_mix must be in [0, 1)")
        self.snp_bins, self.snp_mix = snp_bins, snp_mix
        self.split_scale=split_scale
        self.flow_mode, self.flow_prior = flow, flow_prior
        self.pair_features, self.amp = pair_features, amp
        self.mutation_base = mutation_base
        self.encoder = Encoder(width, depth)
        self.event = _mlp(width, 2*width, 3)
        self.action = nn.Sequential(nn.Linear(4*width+N_EXTRA, 2*width), nn.SiLU())
        self.choices = nn.Linear(2*width, 3)  # pair / splitting lineage / SNP
        # Equal bins use eight logits. SNP bins use eight context-dependent
        # coefficients shared by all intervals of this splitting lineage.
        self.breakpoint = nn.Linear(2*width, 8)
        pool_width = 3 * (2*width) if flow == 'action_pool' else 0
        self.flow_head = _mlp(width+N_GLOBAL+pool_width, 2*width, 1)
        # Copy after policy initialization for paired seed comparisons.
        self.flow_encoder = copy.deepcopy(self.encoder) if flow == 'separate' else None
        for layer in (self.event[-1], self.choices, self.breakpoint, self.flow_head[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def flow_value(self, summary, features, pools=()):
        """Apply the same flow head and prior to sparse and dense features."""
        if self.flow_mode == 'detached':
            summary = summary.detach()
        inputs = torch.cat((summary, features.globals, *pools), 1)
        value = self.flow_head(inputs).squeeze(1).double()
        initial, prior = features.flow_features.unbind(1)
        if self.flow_prior:
            value = value + prior
        if self.flow_mode == 'source':
            value = value * initial
        return value

    def _heads(self, p, *, need_value=True):
        summary, x = self.encoder(p)
        state, kind, left, right = p.candidate.unbind(1)
        a, b = x[left], x[right]
        # Symmetry is exact under exchanging coalescence partners.
        ctx = torch.cat((summary[state], a+b, (a-b).abs(), a*b, p.extra), dim=1)
        features = self.action(ctx)
        event = self.event(summary)
        choice = self.choices(features).gather(1, kind[:, None]).squeeze(1)
        bins = self.breakpoint(features)
        if not need_value:
            return event, choice, bins, None
        flow = self.flow_encoder(p)[0] if self.flow_encoder is not None else summary
        pools = ()
        if self.flow_mode == 'action_pool':
            # The within-event prior is uniform over legal pairs, links or sites.
            # One splitting-lineage embedding represents all of its links.
            weights = (p.cand_prior - p.event_prior[state, kind]).exp().float()
            pooled = weights.new_zeros(3*len(summary), features.size(-1))
            pooled.index_add_(0, 3*state+kind, features.float()*weights[:, None])
            pools = pooled.view(len(summary), 3, -1).unbind(1)
        return event, choice, bins, self.flow_value(flow, p, pools)

    def forward(self, states):
        device = next(self.parameters()).device
        if states and states[0].snp_bins != self.snp_bins:
            raise ValueError("Use State.initial(obs, snp_bins=model.snp_bins) for this policy")
        p = pack(states, device, self.pair_features, self.mutation_base, self.snp_mix)
        amp = self.amp and device.type == 'cuda'
        if amp and not torch.cuda.is_bf16_supported():
            raise RuntimeError("AMP requires CUDA BF16 support. Set amp=False to use FP32.")
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            event, choice, bins, value = self._heads(p)
        # The probabilities of individual choices can differ by many orders
        # of magnitude. Normalize only outside neural autocast, in FP64.
        state, kind, _, _ = p.candidate.unbind(1)
        idx, bid, slot = p.action.unbind(1)
        event_prior = p.event_prior
        if self.split_scale != 1.:
            # Packed inputs share storage and must stay immutable for backward.
            event_prior = event_prior.clone()
            event_prior[:,1] += math.log(self.split_scale)
        p_event = (event.double()+event_prior).log_softmax(1)
        p_choice = _group_normalize(choice.double()+p.cand_prior, 3*state+kind, 3*len(states))
        # C and M have one dummy bin, with log probability exactly zero.
        scores = ((bins[idx].float()*p.snp_features).sum(-1) if self.snp_bins else bins[idx, bid])
        p_bin = _group_normalize(scores.double()+p.bin_prior, idx, len(choice))
        logp = (p_choice+p_event[state, kind])[idx] + p_bin
        menu = logp.new_full((len(states)*p.max_menu,), -torch.inf)
        menu.index_copy_(0, slot, logp)
        return menu.view(len(states), p.max_menu), value
