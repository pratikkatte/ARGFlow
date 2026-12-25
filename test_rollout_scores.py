"""The CUDA training shortcut must reproduce full independent rescoring."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from environment import Observation
from gfn.objectives import objective
from policy import Policy
from training.paths import RolloutScores, rescore, rollout


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
@pytest.mark.parametrize("partial", [False, True])
def test_rollout_gradients(device, partial, monkeypatch):
    # Make the cutoff reproducible even on a machine with no CUDA allocator.
    if device == "cpu" or partial:
        memory = iter([0, 0])
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: next(memory, int(partial)))

    obs = Observation("A", 20, 1., .01, .015, (1., 7.), ((1, 0), (0, 1), (0, 0)))
    other = replace(obs, name="B", r=0.)
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(42)
        model = Policy(8, 1, flow="separate", flow_prior=True, split_scale=1.25)
        # Test gradients through the encoder as well as the output heads.
        with torch.no_grad():
            for head in (model.event[-1], model.flow_head[-1], model.choices, model.breakpoint):
                head.weight.normal_(std=.05)
        model.to(device)
        rng = np.random.default_rng(11)
        scores = RolloutScores(device, limit=1 if partial or device == "cpu" else None)
        paths = rollout(model, [obs]*6 + [other]*2, rng, explore=1, scores=scores)
        # Include both an unseen observation and duplicate visits from replay.
        replay = rollout(None, [replace(obs, name="replay")], rng)
        batch = paths + replay + [paths[0]]
        assert scores.index and (len(scores.menus) == 2 if partial else len(scores.menus) > 2)

        def evaluate(cache):
            q, k, v, mask, groups, count = rescore(model, batch, chunk=5, scores=cache)
            loss = objective(q, k, v, mask, "SubTB", .99)
            grads = torch.autograd.grad(loss, tuple(model.parameters()))
            return q, k, v, mask, groups, count, loss, torch.cat([g.flatten() for g in grads])

        fast, reference = evaluate(scores), evaluate(None)
        assert fast[5] == reference[5]
        for a, b in zip(fast, reference):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)
        policy_paths = [p for p in paths if p.source == "policy"]
        torch.testing.assert_close(fast[0][:len(policy_paths)].sum(1),
                                   fast[0].new_tensor([p.log_behavior for p in policy_paths]),
                                   atol=1e-5, rtol=2e-6)
        with pytest.raises(ValueError, match="inconsistent reward"):
            rescore(model, [replace(paths[0], log_reward=0.)], scores=scores)
