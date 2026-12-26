"""Device and per-bank randomness checks with a self-contained S4 checkpoint."""
import gzip
import json
import math

import pytest
import torch

import sample
from checks import path_check
from configuration import training_settings
from training import network
from training.engine import configure


@pytest.fixture
def sampler_runtime(device):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        devices = [torch.cuda.current_device()] if device == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
def test_bank_device_and_reproducibility(tmp_path, monkeypatch, sampler_runtime, device):
    # At initialization the zero output heads give the analytic unit proposal.
    seed, arm = sample.SEEDS[0], sample.ARMS[0]
    cfg = configure(dict(training_settings(seed, device="cpu"), width=8, depth=1,
                         data="data/S4/test.jsonl", snp_bins=False, wide_lineages=22,
                         wide_intervals=48, mutation_base="unit", split_scale=1., amp=False))
    ck = tmp_path / "tiny.pt"
    torch.save(dict(config=cfg, model=network(cfg).state_dict(), step=sample.STEP), ck)
    digest = sample.sha(ck)
    monkeypatch.setattr(sample, "checkpoint", lambda *args: ck)
    monkeypatch.setattr(sample, "models", {}, raising=False)
    monkeypatch.setattr(sample, "obs", sample.read_data(sample.ROOT / cfg["data"])[0], raising=False)
    monkeypatch.setattr(sample, "DRAWS", 16)
    monkeypatch.setattr(sample, "BATCH", 16)
    if device == "cuda":
        monkeypatch.setitem(sample.EVAL_SPEC, "rollout_backend", "tensor")

    seen, runners = [], []
    rollout = sample.rollout
    make_runner = sample.make_runner

    def check_runner(*args, **kwargs):
        assert kwargs["wide_shape"] == (22, 48)
        return make_runner(*args, **kwargs)

    def check_rollout(model, *args, **kwargs):
        seen.append(next(model.parameters()).device.type)
        runners.append(kwargs["runner"])
        return rollout(model, *args, **kwargs)

    def check_density(path, events):
        result = path_check(path, events, base="unit")
        assert path.log_behavior == pytest.approx(result[0], abs=1e-8)
        return result

    monkeypatch.setattr(sample, "make_runner", check_runner)
    monkeypatch.setattr(sample, "rollout", check_rollout)
    monkeypatch.setattr(sample, "path_check", check_density)

    def draw(folder, rep):
        root = tmp_path / folder
        monkeypatch.setattr(sample, "EVAL", root)
        out = sample.eval_dir(seed, arm)
        for name in ("banks", "failures"):
            (out / name).mkdir(parents=True, exist_ok=True)
        record = sample.run_bank(seed, arm, rep, digest, device=device)
        assert not (out / "progress").exists()
        assert record["device"] == device
        assert record["key"] == sample.key(seed, rep)
        assert record["checked"] == record["rescored"] == sample.DRAWS
        assert record["menu_rows"] > 0 and record["max_target_error"] <= 1e-7
        assert record["max_logq_error"] < 1e-5
        with gzip.open(out / "banks" / f"bank_{rep:02d}.jsonl.gz", "rt") as stream:
            rows = [json.loads(line) for line in stream]
        assert len(rows) == sample.DRAWS
        for r in rows:
            assert math.isfinite(r["logw"])
            assert r["logw"] == r["log_reward"] - r["log_q"]
        return [r["events"] for r in rows]

    def kinds(bank):
        return [[event["kind"] for event in path] for path in bank]

    # Distinct action streams even when ignoring times and breakpoint links.
    first = draw("first", 0)
    second = draw("first", 1)
    assert kinds(first) != kinds(second)
    # Generate the repeat in a fresh output directory to bypass marker reuse.
    torch.default_generator.manual_seed(9081)
    if device == "cuda":
        torch.cuda.manual_seed(9081)
    assert first == draw("repeat", 0)
    assert seen == [device] * 3
    if device == "cuda":
        assert runners[0] is not None and runners[0] is runners[1] is runners[2]


def test_unavailable_gpu_fails_before_checkpoint_load(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sample, "protocol", lambda *a, **kw: pytest.fail("Opened checkpoint"))
    with pytest.raises(RuntimeError, match="CUDA requested but unavailable"):
        sample.evaluate(1, [(sample.SEEDS[0], sample.ARMS[0])], device="cuda")
