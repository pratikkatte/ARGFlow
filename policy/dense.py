"""Score padded batches using the same parameters as the sparse Policy."""
import math

import torch


def _normalize(logits, valid):
    """Masked FP64 log-softmax with zero gradients for empty groups."""
    # An entirely -inf row would produce NaNs even when its output is masked.
    invalid = ~valid
    scores = logits.masked_fill(invalid, torch.finfo(logits.dtype).min)
    return scores.log_softmax(-1).masked_fill(invalid, -torch.inf)


def _pool(features, counts):
    """Mean embedding over legal actions, with an all-zero vector for empty sets."""
    weights = counts.float()
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1)
    return (features.float() * weights.unsqueeze(-1)).sum(1)


def breakpoint_bounds(links, bins):
    """Offsets from the first valid link. Out-of-range bins have zero width."""
    count = links.clamp(1, 8)
    base, rem = links // count, links % count
    begin = bins.clamp_min(0).minimum(count)
    end = (bins+1).clamp_min(0).minimum(count)
    return begin*base + begin*rem // count, end*base + end*rem // count


class DensePolicy:
    """Fixed slots for all pairs, conditional breakpoint bins, and all sites."""

    def __init__(self, model, obs, device, K):
        self.model = model
        self.device = torch.device(device)
        self.amp = model.amp and self.device.type == 'cuda'
        if self.amp and not torch.cuda.is_bf16_supported():
            raise RuntimeError("AMP requires CUDA BF16 support. Set amp=False to use FP32.")
        self.left, self.right = torch.triu_indices(K, K, 1, device=device)
        self.K = K
        self.slots = torch.arange(K+1, device=device)
        self.intervals = None
        self.n_bins = 8
        if model.snp_bins and obs.length > 1:
            from .snp import DenseBins
            self.intervals = DenseBins(obs, device, model.snp_mix)
            self.n_bins = len(obs.snp_edges)-1
        self.bins = torch.arange(self.n_bins, device=device)
        rate = 1. if model.mutation_base == 'unit' else obs.kappa
        self.log_rates = torch.tensor([1., obs.rho, rate], device=device, dtype=torch.float64).log()
        self.log_rates[1] += math.log(model.split_scale)

    def selected_bounds(self, first, length, bid):
        """Absolute link bounds for a single selected bin per row."""
        if self.intervals is None:
            lo, hi = breakpoint_bounds(length, bid)
            return first+lo, first+hi
        return (self.intervals.low[bid].maximum(first),
                self.intervals.high[bid].minimum(first+length))

    def valid_bins(self, f):
        if self.intervals is None:
            return self.bins < f.links[..., None]
        lo, hi = self.intervals.bounds(f.first_link, f.links)
        return hi > lo

    @staticmethod
    def _encode(encoder, f, keep):
        tokens = encoder.token(f.tokens).float()
        pooled = (tokens * f.weight.unsqueeze(-1)).sum(2)
        lines = encoder.lineage(torch.cat((f.lines, pooled), -1))
        x = torch.cat((encoder.summary(f.globals)[:, None], lines), 1)
        for block in encoder.blocks:
            x = block(x, keep)
        x = encoder.norm(x)
        return x[:, 0], x[:, 1:]

    def _heads(self, f, need_value):
        model = self.model
        keep = self.slots <= f.counts[:, None]
        summary, x = self._encode(model.encoder, f, keep)
        # R and M each use a single lineage as both partners.
        sites = x.gather(1, f.presenters.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        a = torch.cat((x.index_select(1, self.left), x, sites), 1)
        b = torch.cat((x.index_select(1, self.right), x, sites), 1)
        ctx = torch.cat((summary[:, None].expand_as(a), a+b, (a-b).abs(), a*b, f.extra), -1)
        features = model.action(ctx)
        p = self.left.numel()
        bins = model.breakpoint(features[:, p:p+self.K].contiguous())
        value = None
        if need_value:
            flow = self._encode(model.flow_encoder, f, keep)[0] if model.flow_encoder is not None else summary
            pools = ()
            if model.flow_mode == 'action_pool':
                q = p + self.K
                pools = (_pool(features[:, :p], f.compatible),
                         _pool(features[:, p:q], f.links),
                         _pool(features[:, q:], f.eligible))
            value = model.flow_value(flow, f, pools).masked_fill(~f.active, 0.)
        return model.event(summary), model.choices(features), bins, value

    def __call__(self, f, *, need_value=True):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            event, choice, bins, value = self._heads(f, need_value)

        # Constant rates cancel within each event, but affect event selection.
        links = f.links.double()
        counts = torch.stack((f.compatible.sum(1), links.sum(1), f.eligible.sum(1)), -1)
        event = _normalize(event.double() + counts.log() + self.log_rates, counts > 0)
        p, q = self.left.numel(), self.left.numel()+self.K
        c = _normalize(choice[:, :p, 0].double(), f.compatible) + event[:, 0:1]
        r = _normalize(choice[:, p:q, 1].double() + links.log(), links > 0) + event[:, 1:2]
        m = _normalize(choice[:, q:, 2].double(), f.eligible) + event[:, 2:3]
        if self.intervals is None:
            start, stop = breakpoint_bounds(f.links.unsqueeze(-1), self.bins)
            widths = stop - start
            logits = bins.double() + widths.double().log()
        else:
            features, prior, widths = self.intervals.inputs(f)
            logits = (bins.float().unsqueeze(-2)*features).sum(-1).double() + prior
        split = _normalize(logits, widths > 0)
        menu = torch.cat((c, (r.unsqueeze(-1) + split).flatten(1), m), 1)

        return menu.masked_fill(~f.active[:, None], -torch.inf), value
