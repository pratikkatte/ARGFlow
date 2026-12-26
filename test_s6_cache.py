"""Parity, memory bounds and recovery for prepacked S6 teacher trajectories."""
import json

import pytest
import torch

from configuration import load_config
from experiments.s6_pretrain import cached, generate, supervised
from training import network, read_checkpoint


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")


@pytest.mark.parametrize("device,storage", [
    ("cpu", "cpu"), pytest.param("cuda", "cuda", marks=cuda), pytest.param("cuda", "cpu", marks=cuda),
])
def test_teacher_cache_matches_full_menu_gradients(device, storage):
    torch.set_num_threads(1)
    torch.manual_seed(134)
    cfg = load_config(supervised.PROFILE)["training"]
    model = network(cfg)
    for head in (model.event[-1], model.choices, model.breakpoint):
        head.reset_parameters()
    model.to(device)
    examples = [generate.example("train", i) for i in (0, 4)] + [generate.example("valid", 1)]
    expected = supervised.teacher_loss(model, examples, 117, backward=True)
    grads = {k: p.grad for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    stored, size = cached.build_cache(examples, cfg, 47, torch.device(storage), 0, 0)
    assert size == sum(b.nbytes for parts in stored for b in parts)
    assert sum(len(b.labels) for parts in stored for b in parts) == sum(len(a) for _, a in examples)
    assert all(sum(len(b.labels) for b in group) <= 47 for group in cached.chunks(stored, 47))
    actual = cached.cached_loss(model, stored, 47, backward=True)
    assert actual.item() == pytest.approx(expected, rel=1e-6, abs=1e-5)
    assert any(grad.abs().sum() > 0 for k, grad in grads.items() if k.startswith("encoder."))
    for k, p in model.named_parameters():
        torch.testing.assert_close(p.grad, grads[k], atol=5e-5, rtol=2e-4)
    with torch.no_grad():
        again = cached.cached_loss(model, stored, 256)
    torch.testing.assert_close(again, actual, atol=1e-5, rtol=1e-6)


def test_cache_limit_and_incomplete_history():
    torch.set_num_threads(1)
    cfg = load_config(supervised.PROFILE)["training"]
    obs, actions = generate.example("train", 0)
    with pytest.raises(ValueError, match="Incomplete"):
        cached.prepare((obs, actions[:-1]), 64, cfg)
    with pytest.raises(MemoryError, match="cache"):
        cached.build_cache([(obs, actions)], cfg, 64, torch.device("cpu"), 0, .01)


def test_saved_dataset_parallel_cache_and_epoch_recovery(tmp_path):
    data = tmp_path / "data"
    digest = generate.generate(data, train_size=5, valid_size=2)
    opts = dict(data_dir=data, batch=3, chunk=256, cache="cpu")
    split, whole = tmp_path / "split", tmp_path / "whole"
    supervised.pretrain(split, **opts, workers=2, epochs=1)
    supervised.pretrain(split, **opts, epochs=2, resume=True)
    supervised.pretrain(whole, **opts, epochs=2)
    a, b = (read_checkpoint(d / "latest.pt") for d in (split, whole))
    assert a["step"] == b["step"] == 4
    assert a["pretrain"]["dataset_sha256"] == digest
    torch.testing.assert_close(a["model"], b["model"], atol=0, rtol=0)
    torch.testing.assert_close(a["optimizer"], b["optimizer"], atol=0, rtol=0)
    rows = [json.loads(line) for line in (split / "history.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [0, 1, 2]
    assert read_checkpoint(split / "best.pt")["validation"] == min(rows[1:], key=lambda r: r["valid_nll_per_path"])
    with pytest.raises(ValueError, match="configuration changed"):
        supervised.pretrain(split, **opts, epochs=3, resume=True, lr=.0001)
    with pytest.raises(ValueError, match="split size"):
        supervised.pretrain(tmp_path / "wrong", **opts, train_size=6)
