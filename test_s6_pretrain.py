"""End-to-end checks for the S6-only simulation experiment."""
import json
from pathlib import Path

import pytest
import torch

from configuration import ROOT, load_config
from environment import State
from experiments.s6_pretrain import finetune, supervised
from likelihood.history import Episode
from training import network, read_checkpoint
from training.paths import rescore


def test_s6_splits_are_distinct_and_reproducible():
    params = supervised.S6
    target = json.loads((ROOT / "data/S6/test.jsonl").read_text())
    assert len(target["genotypes"]) == params["n"]
    assert target["name"] == f"S6-{supervised.TARGET_SEED}-r1-test-0000"
    assert len({supervised.TARGET_SEED, supervised.TRAIN_SEED, supervised.VALID_SEED}) == 3
    panels = []
    for split in ("train", "valid"):
        obs, actions = supervised.example(split, 0)
        assert (obs, actions) == supervised.example(split, 0)
        assert all(getattr(obs, k) == v for k,v in params.items())
        assert all(target[k] == params[k] for k in ("length", "ne", "r", "mu"))
        assert sorted(a.i for a in actions if a.kind == "M") == list(range(obs.m))
        panels.append(obs.positions)
    assert len(set([*panels, tuple(target["positions"])])) == 3
    with pytest.raises(KeyError):
        supervised.example("test", 0)


def test_teacher_matches_exact_link_rescoring_and_gradients():
    torch.set_num_threads(1)
    model = network(load_config(supervised.PROFILE)["training"])
    batch = [supervised.example("train", i) for i in (0, 1)]
    paths = []
    for obs, actions in batch:
        state = State.initial(obs, snp_bins=True)
        reward = 0.
        for action in actions:
            reward += state.log_weight(action)
            state = state.step(action)
        assert state.terminal
        paths.append(Episode(obs, actions, reward, 0., "simulation"))
    measured = supervised.teacher_loss(model, batch, chunk=31, backward=True)
    grad = model.breakpoint.weight.grad.clone()
    assert grad.abs().sum() > 0
    assert all(p.grad is None for p in model.flow_head.parameters())
    model.zero_grad(set_to_none=True)
    q, _, _, valid, *_ = rescore(model, paths, chunk=512)
    loss = -q[valid].sum()/len(paths)
    assert measured == pytest.approx(loss.item(), abs=1.e-6)
    loss.backward()
    torch.testing.assert_close(grad, model.breakpoint.weight.grad, atol=2e-5, rtol=1e-5)


def test_independent_pretraining_and_paired_fits(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    before = Path.read_text

    def no_panel(path, *args, **kwargs):
        assert "truth" not in path.parts and path.name != "test.jsonl"
        return before(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", no_panel)
        checkpoint = supervised.pretrain(tmp_path / "pre", train_size=2, valid_size=1,
                                          epochs=1, batch=2, chunk=64, device="cpu")
    saved = read_checkpoint(checkpoint)
    assert saved["step"] == 1 and saved["pretrain"]["excluded_seed"] == 90326
    assert saved["model"]["flow_head.2.weight"].abs().sum() == 0
    assert saved["model"]["choices.weight"].abs().sum() > 0
    for key in ("scratch", "warm"):
        args = finetune.settings(tmp_path / key, seed=1, pilot=True)
        assert args["data"] == "data/S6/test.jsonl"
        assert (args["objective"], args["lam"]) == ("SubTB", .99)
        assert args["conditional_weight"] == args["tb_weight"] == 0.
        assert args["ess_weight"] == args["ess_gamma"] == args["ess_prefix_mix"] == 0.
        assert args["steps"] == args["decay_steps"] == 5000
    with pytest.raises(FileExistsError):
        finetune.run(tmp_path, initial_policy=checkpoint, pilot=True)
    saved["pretrain"]["train_seed"] = 90326
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="independent"):
        finetune.run(tmp_path / "leak", initial_policy=checkpoint, pilot=True)
    assert not (tmp_path / "leak").exists()


def test_pretraining_wandb_resume(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from experiments.s6_pretrain.supervised import pretrain

    calls, steps = [], []

    def init(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(log=lambda row, step: steps.append(step), finish=lambda: None)

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init, Settings=dict))
    monkeypatch.delenv("WANDB_MODE", raising=False)
    opts = dict(train_size=2, valid_size=1, batch=2, wandb_project="demo")
    pretrain(tmp_path / "pretrain", epochs=1, **opts)
    pretrain(tmp_path / "pretrain", epochs=2, resume=True, **opts)
    assert calls[0]["id"] == calls[1]["id"]
    assert all(c["resume"] == "allow" and c["project"] == "demo" for c in calls)
    assert steps == [0, 1, 2]
