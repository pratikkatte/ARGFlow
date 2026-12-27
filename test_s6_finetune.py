"""Safety and monitoring tests for the S6 fine-tuning launcher."""
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.s6_pretrain import finetune
from training import network


def test_missing_cuda_creates_no_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        finetune.run(tmp_path / "run", stop=1)
    assert not list(tmp_path.iterdir())


def test_cuda_monitor_and_performance_logs(tmp_path, monkeypatch):
    out = tmp_path / "run"
    # Exercise orchestration on CPU without requiring CUDA or an expensive rollout.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "test")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3 << 20)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 5 << 20)
    expected = finetune.load_config(finetune.PROFILE)["evaluation"]

    def sample(model, observations, rng, cap, runner):
        assert all(o.name == "S6-90326-r1-test-0000" for o in observations)
        assert not model.training and not torch.is_grad_enabled()
        return [SimpleNamespace(log_reward=0., log_behavior=0., size=3) for _ in observations]

    def fake_train(cfg, *, monitor_every, on_monitor, **kwargs):
        assert monitor_every == expected["monitor_every"]
        out.mkdir()
        path = out / "snapshot.pt"
        torch.save(dict(config=dict(cfg, device="cpu"), model=network(cfg).state_dict(),
                        step=monitor_every), path)
        before = torch.get_rng_state()
        on_monitor(path)
        assert torch.equal(before, torch.get_rng_state())

    monkeypatch.setattr(finetune, "train", fake_train)
    monkeypatch.setattr(finetune.compare, "rollout", sample)
    finetune.run(out, stop=expected["monitor_every"])
    row = json.loads((out / "monitor.jsonl").read_text())
    assert row["n"] == expected["draws"] and row["master"] == expected["master"]
    assert row["ess"] == pytest.approx(row["n"])
    perf = json.loads((out / "performance.jsonl").read_text())
    assert perf["peak_allocated_mib"] == 3 and perf["peak_reserved_mib"] == 5
    assert perf["updates_per_second"] == pytest.approx(perf["step"] / perf["wall_seconds"])


def test_pilot_resume_checks_manifest_and_incremental_throughput(tmp_path, monkeypatch):
    out = tmp_path / "run"

    def fake_train(cfg, *, resume, stop, monitor_every, **kwargs):
        assert monitor_every == 0
        if resume:
            cfg = finetune.read_checkpoint(resume)["config"]
        else:
            out.mkdir()
        torch.save(dict(config=cfg, step=stop), out / cfg["files"]["latest"])

    monkeypatch.setattr(finetune, "train", fake_train)
    finetune.run(out, pilot=True, stop=1)
    finetune.run(out, pilot=True, stop=4, resume=True)
    perf = [json.loads(line) for line in (out / "performance.jsonl").read_text().splitlines()]
    assert [(r["start_step"], r["step"]) for r in perf] == [(0, 1), (1, 4)]
    assert perf[1]["updates_per_second"] == pytest.approx(3 / perf[1]["wall_seconds"])
    assert not (out / "monitor.jsonl").exists()
    manifest = tmp_path / "run.inputs.json"
    state = json.loads(manifest.read_text())
    state["experiments/s6_pretrain/finetune.py"] = "different"
    manifest.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="inputs have changed"):
        finetune.run(out, pilot=True, stop=5, resume=True)
    assert finetune.read_checkpoint(out / "latest.pt")["step"] == 4


def test_wandb_follower_unlocks_before_flush(tmp_path, monkeypatch):
    from wandb_metrics import training_active

    out = tmp_path / "warm"

    def start(command, **kwargs):
        assert training_active(out)
        assert command[-4:] == ["--project", "demo", "--stop", "35"]

        def wait(timeout):
            assert not training_active(out)

        return SimpleNamespace(wait=wait, returncode=0)

    monkeypatch.setattr(finetune.subprocess, "Popen", start)
    with finetune.follow_metrics(out, "demo", 35):
        assert training_active(out)
    assert not training_active(out)
