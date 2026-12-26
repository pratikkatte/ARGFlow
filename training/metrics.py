"""Progress diagnostics. Only fresh policy draws share the current proposal."""
from collections import defaultdict
import shutil
import sys

import numpy as np
import torch

from importance import log_weights, normalize


def weight_summary(logw):
    """Use the same ordered-path estimator and sample variance as analyze.py."""
    weights, log_z = normalize(logw)
    n = len(weights)
    ess = 1. / float(weights @ weights)
    return weights, dict(n=n, ess=ess, ess_frac=ess/n, log_z=float(log_z),
                         max_weight=float(weights.max()),
                         logw_var=float(np.var(logw, ddof=1)) if n > 1 else None)


def policy_summary(fresh):
    """Pool microbatches for one update, keeping different targets separate."""
    panels = defaultdict(list)
    for path in fresh:
        if path.source == "policy":
            panels[path.obs.name].append(path)
    if not panels:
        return {"n": 0}
    results = {}
    for name, paths in panels.items():
        _, row = weight_summary(log_weights(paths))
        lengths = [p.size for p in paths]
        row.update(mean_decisions=sum(lengths)/len(lengths), longest=max(lengths))
        results[name] = row
    if len(results) == 1:
        return next(iter(results.values()))
    return dict(n=sum(row["n"] for row in results.values()), by_observation=results)


def weight_text(row):
    if not row["n"]:
        return "N 0  no policy draws"
    if "by_observation" in row:
        return f"N {row['n']}  weights by observation in JSONL"
    var = "n/a" if row["logw_var"] is None else f"{row['logw_var']:.3g}"
    return (f"N {row['n']}  ESS/N {row['ess_frac']:.2%}  Var(log w) {var}  "
            f"max w {row['max_weight']:.2%}  log Z {row['log_z']:.3f}")


def progress_line(*sections):
    """Wrap between metric groups in a terminal. Keep redirected logs one line per update."""
    width = shutil.get_terminal_size().columns if sys.stdout.isatty() else float("inf")
    lines = [sections[0]]
    for section in sections[1:]:
        joined = f"{lines[-1]}  |  {section}"
        if len(joined) <= width:
            lines[-1] = joined
        else:
            lines.append("    " + section)
    return "\n".join(lines)


class ClipWindow:
    """Count every update between reports. Keep counters on the training device."""

    def __init__(self, cfg, device, saved=None):
        self.limit = cfg["clip"]
        self.groups = ("encoder", "policy", "flow") if cfg["clip_mode"] == "independent" else ()
        self.counts = torch.zeros(1 + len(self.groups), device=device, dtype=torch.long)
        self.updates = 0
        if saved:
            self.counts.copy_(saved["counts"])
            self.updates = saved["updates"]

    def state(self):
        return dict(counts=self.counts, updates=self.updates)

    def add(self, total, norms):
        if self.groups:
            clipped = torch.stack([norms[k] for k in self.groups]) > self.limit
            self.counts[0] += clipped.any()
            self.counts[1:] += clipped
        else:
            self.counts[0] += total > self.limit
        self.updates += 1

    def summary(self, *, reset):
        counts = self.counts.tolist()
        row = dict(clip_updates=self.updates, clip_fraction=counts[0] / self.updates)
        for name, count in zip(self.groups, counts[1:]):
            row["clip_fraction_" + name] = count / self.updates
        if reset:
            self.counts.zero_()
            self.updates = 0
        return row


def progress_text(cfg, row):
    timing = (f"  {row['update_seconds']:.2f}s/update  sparse {row['fresh_sparse_batches']}"
              if 'fresh_sparse_batches' in row and 'update_seconds' in row else '')
    lengths = (f"  actions {row['mean_decisions']:.1f} mean / {row['longest']} max"
               if 'mean_decisions' in row else '')
    return progress_line(
        f"train seed {cfg['seed']}  step {row['step']}/{cfg['steps']}  "
        f"{cfg['objective']} loss {row['loss']:.5g}  lr {row['lr']:.3g}  {row['seconds']:.1f}s{timing}",
        weight_text(row) + lengths,
        f"grad {row['grad']:.3g} (encoder {row['grad_encoder']:.3g}, "
        f"policy {row['grad_policy']:.3g}, flow {row['grad_flow']:.3g})",
        f"clip {row['clip_fraction']:.1%} ({row['clip_updates']} updates)",
    )
