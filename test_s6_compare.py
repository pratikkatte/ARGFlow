"""Keep the transfer comparison independent of fitting and normalize each bank once."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from configuration import ROOT, load_config, training_settings
from experiments.s6_pretrain import compare
from training import network


def test_paired_s6_banks(tmp_path, monkeypatch):
    cfg = training_settings(1, device="cpu", config=load_config(ROOT / "configs/s6-snp-adaptive-ess.yaml"))
    cfg["data"] = "simulation-training-data-must-not-be-used.jsonl"
    ck = tmp_path / "policy.pt"
    torch.save(dict(config=cfg, model=network(cfg).state_dict(), step=1), ck)
    chunks = []

    def sample(model, observations, rng, cap, runner):
        assert all(o.name == "S6-90326-r1-test-0000" for o in observations)
        assert not model.training and not torch.is_grad_enabled()
        z = rng.normal(size=len(observations))
        chunks.append(z)
        return [SimpleNamespace(log_reward=x, log_behavior=0., size=3) for x in z]

    monkeypatch.setattr(compare, "rollout", sample)
    before = torch.get_rng_state()
    row = compare.evaluate(ck, draws=5, batch=2, master=1820)
    assert torch.equal(torch.get_rng_state(), before)
    assert [len(z) for z in chunks] == [2, 2, 1]
    z = np.concatenate(chunks)
    w = np.exp(z)
    assert row["ess"] == pytest.approx(w.sum() ** 2 / (w @ w))
    assert row["ess_frac"] == pytest.approx(row["ess"] / 5)
    assert row["logw_var"] == pytest.approx(z.var(ddof=1))
    assert row["max_weight"] == pytest.approx(w.max() / w.sum())
    assert row["mean_decisions"] == 3
    assert row["log_z"] == pytest.approx(np.log(w.mean()))
    assert json.loads(json.dumps(row, allow_nan=False)) == row
    assert compare.evaluate(ck, draws=5, batch=2, master=1820) == row
    assert compare.evaluate(ck, draws=5, batch=2, master=1821)["log_z"] != row["log_z"]


def test_pooled_importance_metrics():
    streams = [np.array([-999., -1010., -1009.]), np.array([-1005., -1001.])]
    banks = []
    for i, values in enumerate(streams):
        _, metrics = compare.weight_summary(values)
        banks.append(dict(checkpoint="warm", observation="S6", seed=1, step=0,
                          master=i, mean_logw=values.mean(), mean_decisions=42.,
                          longest=50, **metrics))
    result = compare.pool(banks)
    _, expected = compare.weight_summary(np.concatenate(streams))
    for k, v in expected.items():
        assert result[k] == pytest.approx(v)
    with pytest.raises(ValueError, match="Repeated"):
        compare.pool(banks + banks)
    with pytest.raises(ValueError, match="same frozen"):
        compare.pool([banks[0], dict(banks[1], checkpoint="scratch")])
