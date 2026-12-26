"""Round-trip and isolation tests for server-generated ordered S6 histories."""
import json
import subprocess
import sys

import pytest

from experiments.s6_pretrain import generate as s6


def test_parallel_cli_reproduces_serial_bytes(tmp_path):
    serial, parallel = tmp_path / "one", tmp_path / "two"
    digest = s6.generate(serial, train_size=17, valid_size=2)
    proc = subprocess.run([sys.executable, "-B", "-m", "experiments.s6_pretrain.generate",
                           str(parallel), "--train-size", "17", "--valid-size", "2",
                           "--workers", "2"], text=True, capture_output=True, check=True)
    assert digest in proc.stdout
    for file in serial.iterdir():
        assert file.read_bytes() == (parallel / file.name).read_bytes()
    train, valid, other = s6.load_dataset(parallel)
    assert digest == other
    for split, count, rows in (("train", 17, train), ("valid", 2, valid)):
        assert len(rows) == count
        assert rows == [s6.example(split, i) for i in range(count)]
    assert {o.name for o, _ in train}.isdisjoint(o.name for o, _ in valid)
    with pytest.raises(FileExistsError):
        s6.generate(serial, train_size=1, valid_size=1)
    assert s6.load_dataset(serial)[2] == digest


def test_loader_rejects_tampering(tmp_path):
    out = tmp_path / "sim"
    s6.generate(out, train_size=2, valid_size=1)
    manifest = out / s6.MANIFEST
    original = manifest.read_bytes()
    spec = json.loads(original)
    spec["train_seed"] = s6.TARGET_SEED
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="seeds"):
        s6.load_dataset(out)
    manifest.write_bytes(original)
    train = out / "s6-pretrain-train.jsonl"
    lines = train.read_bytes().splitlines(keepends=True)
    train.write_bytes(lines[0])
    with pytest.raises(ValueError, match="count or checksum"):
        s6.load_dataset(out)
    train.write_bytes(b" " + b"".join(lines))
    with pytest.raises(ValueError, match="checksum"):
        s6.load_dataset(out)
    train.write_bytes(b"".join(reversed(lines)))
    with pytest.raises(ValueError, match="panel"):
        s6.load_dataset(out)


def test_failed_generation_never_publishes_partial_data(tmp_path, monkeypatch):
    out = tmp_path / "sim"
    with pytest.raises(ValueError):
        s6.generate(out, workers=0)
    example = s6.example

    def incomplete(split, index):
        obs, actions = example(split, index)
        return obs, actions if split == "train" else actions[:-1]

    monkeypatch.setattr(s6, "example", incomplete)
    with pytest.raises(ValueError, match="Incomplete trajectory"):
        s6.generate(out, train_size=2, valid_size=1)
    assert not out.exists()
    assert not list(tmp_path.iterdir())
