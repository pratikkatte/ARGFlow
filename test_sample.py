"""E5.5 frozen inference checks with a temporary replay of old E5.3 draws."""
import gzip
from itertools import islice
import json
from types import SimpleNamespace

import pytest
import torch

import sample


def test_streams_and_audit_plan():
    assert sample.ARMS == ['A','B']
    assert sample.SEEDS == [17,27,37,47,57]
    keys = {tuple(sample.key(s,r)) for s in sample.SEEDS for r in range(sample.COUNT)}
    assert len(keys) == 100 and min(keys) == (561210,17,5000,0)
    assert max(keys) == (561210,57,5000,19)
    assert sample.DRAWS == 8192 and sample.BATCH == 32 and sample.CAP == 10000
    assert sum(map(sample.regular, range(sample.DRAWS))) == 512
    assert sample.regular(0) and not sample.regular(32) and sample.regular(512)


def test_menu_checks():
    states = [SimpleNamespace(menu=[1]), SimpleNamespace(menu=[1,2])]
    sample.verify_menu(None, (states,), (torch.tensor([[1.,0.],[.3,.7]],dtype=torch.double).log(),))
    for invalid in ([[1.,0.],[1.,0.]], [[1.,1.],[.3,.7]], [[1.,0.],[.3,.6]]):
        with pytest.raises(ArithmeticError):
            sample.verify_menu(None, (states,), (torch.tensor(invalid,dtype=torch.double).log(),))


def test_archived_bank_prefix(monkeypatch, tmp_path):
    old = sample.ROOT.parent/'argflow_e5_3/results'
    ck = old/'train/17/B/step005000.pt'
    ref = old/'eval/17/B/banks/bank_00.jsonl.gz'
    if not ck.is_file() or not ref.is_file():
        pytest.skip('E5.3 reference checkpoint and bank needed for parity test')
    monkeypatch.setattr(sample, 'MASTER', 561210)
    monkeypatch.setattr(sample, 'DRAWS', 96)
    monkeypatch.setattr(sample, 'EVAL', tmp_path)
    monkeypatch.setattr(sample, 'checkpoint', lambda *args: ck)
    monkeypatch.setattr(sample, 'models', {}, raising=False)
    monkeypatch.setattr(sample, 'obs', sample.read_data(sample.OBS)[0], raising=False)
    torch.set_num_threads(1)
    out = tmp_path/'17/B'
    for name in ('banks','failures','progress'):
        (out/name).mkdir(parents=True)
    digest = sample.sha(ck)
    info = sample.run_bank(17, 'B', 0, digest)
    actual = out/'banks/bank_00.jsonl.gz'
    with gzip.open(ref, 'rt') as stream:
        reference = [json.loads(line) for line in islice(stream,sample.DRAWS)]
    with gzip.open(actual, 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == info['checked'] == sample.DRAWS
    for row,old in zip(rows,reference):
        assert row.pop('batch_end_seconds') > 0.
        assert row == {k:old[k] for k in ('draw','logw','log_reward','log_q','jumps','events')}
    assert info['regular_checked'] == 32 and info['top_checked'] == 1
    assert info['top_draws'] == [max(rows,key=lambda row:row['logw'])['draw']]
    assert info['rescored'] == 33
    assert sample.run_bank(17, 'B', 0, digest) == info
    with pytest.raises(ValueError):
        sample.run_bank(17, 'B', 0, 'different checkpoint')
    with actual.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError):
        sample.run_bank(17, 'B', 0, digest)
