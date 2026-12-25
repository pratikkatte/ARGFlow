"""Compare ordered tensor transitions against the sparse Python environment."""
from pathlib import Path
import random

import pytest
import torch

from environment import Action, Observation, State, read_data
from environment.batched import BatchedState


@pytest.fixture(params=[
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
def device(request):
    return request.param


def step(batch, actions):
    # Dummy actions intentionally contain out-of-range indices.
    rows = [("CRM".index(a.kind), a.i, a.j, True) if a else (1, -42, 9999, False)
            for a in actions]
    columns = zip(*rows)
    return batch.step(*(torch.tensor(v, device=batch.left.device) for v in columns))


def test_mixed_trajectories(device):
    obs, = read_data(Path(__file__).parent / "data/S4/test.jsonl")
    states = [State.initial(obs)] * 8
    batch = BatchedState.initial(obs, len(states), device, K=24, S=32)
    rng = random.Random(51)
    visited = set()
    for _ in range(200):
        actions = []
        for s in states:
            if s.terminal:
                actions.append(None)
                continue
            weights = [a.size * (1. if a.kind == "M" else s.rate_of(a)) for a in s.menu]
            a, = rng.choices(s.menu, weights)
            if a.kind == "R":
                a = Action("R", a.i, rng.randrange(a.j, a.stop))
            actions.append(a)
            visited.add(a.kind)
        if not any(actions):
            break
        batch = step(batch, actions)
        states = [s.step(a) if a else s for s, a in zip(states, actions)]
        assert not batch.overflow.any()
        assert batch.to_states() == states
        assert batch.counts.tolist() == [len(s.lineages) for s in states]
        assert not ((batch.bits == 0) & ((batch.left != 0) | (batch.right != 0))).any()
    assert all(s.terminal for s in states)
    assert visited == set("CRM")


def test_gapped_material_and_capacity(device):
    obs = Observation("empty", 20, 1., 0., .1, (), ((), ()))
    s = State.initial(obs).step(Action("R", 0, 5)).step(Action("R", 2, 12)).step(Action("C", 1, 3))
    # Lineage 1 is the middle interval. Lineage 2 carries both ends.
    actions = [Action("C", 0, 2), Action("R", 2, 8), Action("C", 1, 2), None]
    rows = [s] * len(actions)
    small = BatchedState.from_states(rows, device, K=3, S=2)
    result = step(small, actions)
    # Only the first two paths exceed their respective segment and lineage capacities.
    assert result.overflow.tolist() == [True, True, False, False]
    assert result.to_states() == [s, s, s.step(actions[2]), s]
    assert step(result, [actions[2], actions[2], None, None]).to_states() == result.to_states()
    assert small.to_states() == rows
    large = BatchedState.from_states(rows, device, K=4, S=3)
    result = step(large, actions)
    assert not result.overflow.any()
    assert result.to_states() == [s.step(a) if a else s for a in actions]


def test_representation_limits():
    obs = Observation("large", 1, 1., 0., 0., (), ((),) * 64)
    with pytest.raises(ValueError, match="int64"):
        BatchedState.initial(obs, 1, "cpu", K=64, S=1)
    with pytest.raises(ValueError, match="capacity"):
        BatchedState.from_states([State.initial(Observation("a", 1, 1., 0., 0., (), ((), ())))],
                                 "cpu", K=1, S=1)
