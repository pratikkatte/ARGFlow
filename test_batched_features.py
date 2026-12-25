"""Check dense masks, physical rates and all policy inputs against sparse packing."""
from dataclasses import replace
from itertools import combinations

import pytest
import torch

from environment import Action, Observation, State
from environment.batched import BatchedState
from policy.batched import FeatureBuilder
from policy.features import pack


def observations():
    yield Observation("single", 1, 1., 0., 0., (), ((), ()))
    yield Observation("sites", 14, 1., .01, .02, (.5, 1., 5., 10.25, 12.5),
                      ((1, 0, 1, 0, 1), (0, 1, 0, 1, 0), (0, 0, 0, 0, 0)))


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
@pytest.mark.parametrize("obs", list(observations()), ids=lambda o: o.name)
@pytest.mark.parametrize("pair_features", [True, False])
def test_features(device, obs, pair_features):
    K, S = 6, 4
    states = [State.initial(obs)]
    if obs.m:
        # The first join leaves a gap. The last resolves just part of the region.
        for a in (Action("R", 0, 1), Action("R", 3, 5), Action("C", 2, 4),
                  Action("M", 2), Action("M", 1), Action("M", 0), Action("M", 3),
                  Action("M", 4), Action("C", 0, 1), Action("C", 1, 2)):
            states.append(states[-1].step(a))
    build = FeatureBuilder(obs, device, K, pair_features=pair_features)
    f = build(BatchedState.from_states(states, device, K, S))
    expected = pack(states, "cpu", pair_features)
    assert f.active.all()
    torch.testing.assert_close(f.globals.cpu(), expected.globals)
    torch.testing.assert_close(f.flow_features.cpu(), expected.flow_features)
    live = torch.arange(K) < expected.n_lines[:, None]
    torch.testing.assert_close(f.lines.cpu()[live], expected.lines)
    candidates = torch.cat((f.compatible, f.links > 0, f.eligible), 1)
    torch.testing.assert_close(f.extra.cpu()[candidates.cpu()], expected.extra)
    offset = 0
    for b, state in enumerate(states):
        pairs = [(a.i, a.j) for a in state.coalescences]
        assert f.compatible[b].tolist() == [p in pairs for p in combinations(range(K), 2)]
        assert f.rate[b].item() == pytest.approx(state.rate, rel=1e-14)
        assert f.eligible[b].tolist() == [j in state.eligible for j in range(obs.m)]
        for j in state.eligible:
            assert state.material[f.presenters[b, j].item()].matches & (1 << j)
        for i, line in enumerate(state.material):
            assert f.links[b, i].item() == (line.links if obs.rho else 0)
            owned = expected.owner == offset
            # Sparse packing interleaves intervals and sites. Dense packing
            # concatenates the two groups and ignores padding during pooling.
            order = expected.tokens[owned, 0].argsort(stable=True)
            mask = f.weight[b, i].cpu() > 0
            torch.testing.assert_close(f.tokens[b, i].cpu()[mask], expected.tokens[owned][order])
            torch.testing.assert_close(f.weight[b, i].cpu()[mask], expected.weight[owned][order])
            offset += 1


def test_inactive_rows():
    obs = Observation("done", 9, 1., 0., .01, (), ((), ()))
    start = State.initial(obs)
    terminal = start.step(Action("C", 0, 1))
    batch = BatchedState.from_states([start, terminal, start], "cpu", 3, 2)
    f = FeatureBuilder(obs, "cpu", 3)(replace(batch, overflow=torch.tensor([False, False, True])))
    assert f.active.tolist() == [True, False, False]
    assert not f.compatible[1:].any() and not f.links[1:].any() and not f.eligible[1:].any()
    assert all(torch.isfinite(t).all() for t in vars(f).values())
