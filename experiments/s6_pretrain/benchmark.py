"""Check gradients and benchmark one batch of S6 supervised forward + backward passes."""
import argparse
from contextlib import redirect_stdout
import json
from statistics import median
import sys
from time import perf_counter

import torch

from configuration import load_config
from training import network
from .cached import build_cache, cached_loss
from .generate import MODEL_SEED, example
from .supervised import PROFILE, teacher_loss


def benchmark(*, device, batch, chunk, repeats, workers):
    device = torch.device(device)
    cuda = device.type == "cuda"
    torch.set_num_threads(1)
    torch.manual_seed(MODEL_SEED)
    cfg = load_config(PROFILE)["training"]
    model = network(cfg)
    model.flow_head.requires_grad_(False)
    # Nonzero outputs also exercise gradients through the shared encoder.
    with torch.no_grad():
        for head in (model.event[-1], model.choices, model.breakpoint):
            head.weight.normal_(std=.02)
            head.bias.normal_(std=.02)
    model.to(device)
    rows = [example("train", i) for i in range(batch)]
    states = sum(len(actions) for _, actions in rows)

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    sync()
    start = perf_counter()
    with redirect_stdout(sys.stderr):
        prepared, nbytes = build_cache(rows, cfg, chunk, device, workers, limit_mib=0)
    sync()
    setup_seconds = perf_counter() - start

    def step(loss, inputs):
        model.zero_grad(set_to_none=True)
        return loss(model, inputs, chunk, backward=True)

    def gradients():
        return torch.cat([p.grad.detach().flatten() for p in model.parameters()
                          if p.requires_grad]).cpu()

    # Warm up both paths and fail before reporting throughput on a mismatch.
    reference = float(step(teacher_loss, rows))
    expected = gradients()
    actual = float(step(cached_loss, prepared))
    observed = gradients()
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-5)
    torch.testing.assert_close(observed, expected, rtol=2e-4, atol=3e-5)

    def measure(loss, inputs):
        model.zero_grad(set_to_none=True)
        sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
        durations = []
        for _ in range(repeats):
            start = perf_counter()
            step(loss, inputs)
            sync()
            durations.append(perf_counter() - start)
        elapsed = median(durations)
        result = dict(median_seconds=elapsed, states_per_second=states / elapsed)
        if cuda:
            # The same resident cache exists for both timings.
            result["step_peak_mib"] = (torch.cuda.max_memory_allocated(device) - baseline) / 2**20
        return result

    sparse = measure(teacher_loss, rows)
    cached = measure(cached_loss, prepared)
    return dict(device=torch.cuda.get_device_name(device) if cuda else "cpu",
                batch=batch, chunk=chunk, repeats=repeats, workers=workers, states=states,
                cache_build_seconds=setup_seconds, cache_mib=nbytes / 2**20,
                nll_per_path=actual, abs_nll_error=abs(reference - actual),
                max_abs_grad_error=(expected - observed).abs().max().item(),
                sparse=sparse, cached=cached,
                speedup=sparse["median_seconds"] / cached["median_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if min(args.batch, args.chunk, args.repeats) < 1 or args.workers < 0:
        parser.error("Batch, chunk and repeats must be positive and workers nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable, use --device cpu for a CPU-only check")
    print(json.dumps(benchmark(**vars(args)), indent=2, allow_nan=False))
