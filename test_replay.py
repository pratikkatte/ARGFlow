"""FIFO and ranking invariants of the matched replay intervention."""
from pathlib import Path
import numpy as np
import pytest
from environment import read_data
from likelihood.history import Episode
from training.replay import Replay

OBS, = read_data(Path(__file__).resolve().parent / "data/S4/test.jsonl")


@pytest.mark.parametrize("mode", ["high_weight", "uniform_fifo"])
def test_fifo(mode):
    rng = np.random.default_rng(901)
    # Higher importance ratio, lower raw reward. Wrong reward-only priority would invert this test.
    paths = [Episode(OBS, (), -float(i), -2.*i) for i in range(262)]
    buffer = Replay(256, mode)
    buffer.add(paths[:255], rng)
    assert not buffer.draw(2, rng)
    buffer.add(paths[255:], rng)
    assert buffer.items == paths[6:]
    expected = paths[-26:][::-1] if mode == "high_weight" else paths[6:]
    mirror = np.random.default_rng(901)
    for _ in range(64):
        draw = buffer.draw(2, rng)
        assert len(set(draw)) == 2
        assert draw == [expected[i] for i in mirror.choice(len(expected), 2, replace=False)]
    restored = Replay(256, mode)
    restored.restore(buffer.state(), {OBS.name: OBS})
    assert restored.seen == 262
    assert restored.items == paths[6:]
    assert restored.draw(2, rng) == [expected[i] for i in mirror.choice(len(expected), 2, replace=False)]


def test_no_replay():
    buffer = Replay(1024, "diverse")
    assert buffer.draw(0, np.random.default_rng()) == []


def test_tuned_top_fraction():
    paths = [Episode(OBS, (), -float(i), -2.*i) for i in range(8)]
    rng = np.random.default_rng(42)
    replay = Replay(8, "high_weight", top_fraction=.25)
    replay.add(paths, rng)
    assert set(replay.draw(2, rng)) == set(paths[-2:])
