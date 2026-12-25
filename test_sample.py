"""Frozen inference checks including replay of the archived E5.4 B proposal."""
import gzip
from itertools import islice
import json
from types import SimpleNamespace

import pytest
import torch

import sample


def test_streams_and_audit_plan():
    assert sample.ARMS == ['B']
    assert sample.STEP == 5000
    assert sample.SEEDS == [17,27,37,47,57]
    keys = {tuple(sample.key(s,r)) for s in sample.SEEDS for r in range(sample.COUNT)}
    assert len(keys) == 10 and min(keys) == (561210,17,5000,0)
    assert max(keys) == (561210,57,5000,1)
    assert sample.DEVICE == "cuda" and sample.COUNT * sample.DRAWS == 1024
    assert sample.DRAWS == 512 and sample.BATCH == 128 and sample.CAP == 10000
    assert sum(map(sample.regular, range(sample.DRAWS))) == 128
    assert sample.regular(0) and not sample.regular(128)
    assert len({sample.cuda_seed(s,r) for s in sample.SEEDS for r in range(sample.COUNT)}) == 10


def test_menu_checks():
    states = [SimpleNamespace(menu=[1]), SimpleNamespace(menu=[1,2])]
    assert sample.menu_valid((states,), (torch.tensor([[1.,0.],[.3,.7]],dtype=torch.double).log(),))
    for invalid in ([[1.,0.],[1.,0.]], [[1.,1.],[.3,.7]], [[1.,0.],[.3,.6]]):
        assert not sample.menu_valid((states,), (torch.tensor(invalid,dtype=torch.double).log(),))


def test_final_checkpoint_protocol_with_tuned_width(monkeypatch, tmp_path):
    """A tuned CUDA configuration can be validated and scored on CPU."""
    seed = sample.SEEDS[0]
    monkeypatch.setattr(sample, 'TRAIN', tmp_path)
    settings = sample.training_settings(seed, device='cuda')
    settings['width'] = 16
    monkeypatch.setattr(sample, 'training_settings', lambda seed, device: dict(settings,device=device))
    expected = sample.configure(settings)
    net = sample.network(expected)
    expected.update(initialized_from=None, parameters=sum(p.numel() for p in net.parameters()))
    ck = sample.checkpoint(seed, 'B')
    ck.parent.mkdir(parents=True)
    (ck.parent/'config.json').write_text(json.dumps(expected))
    # A completed fit can retain the previous loader and YAML provenance.
    sources = {'config.yaml': 'a' * 64,
               'configuration.py': 'e09b4ff2fe8c10234bf7204820092ff508b54a0aa95c15c265006be790716b9a',
               'policy/__init__.py': sample.sha(sample.ROOT/'policy/__init__.py')}
    (ck.parent/'sources.json').write_text(json.dumps(sources))
    (ck.parent.parent/'B.inputs.json').write_text(json.dumps(sources))
    payload = dict(step=sample.STEP, model=net.state_dict(), config=expected)
    torch.save(payload, ck)
    spec = sample.protocol(seed, 'B', device='cpu')
    assert spec['device'] == 'cpu'
    assert spec['stage'] == 'final' and spec['model'] == expected
    assert spec['engines']['policy/__init__.py'] == sources['policy/__init__.py']
    assert spec['engines']['config.yaml'] == sample.sha(sample.ROOT/'config.yaml')
    with pytest.raises(ValueError, match='Training source changed'):
        sample.check_training_sources({**sources, 'policy/__init__.py':'0' * 64})
    settings['lam'] = .90
    with pytest.raises(ValueError, match="Checkpoint and registered configuration differ"):
        sample.protocol(seed, 'B')
    settings['lam'] = .99
    torch.save(dict(payload, step=sample.STEP-1), ck)
    with pytest.raises(ValueError, match="Checkpoint and registered configuration differ"):
        sample.protocol(seed, 'B')


def test_archived_bank_prefix(monkeypatch, tmp_path):
    old = sample.ROOT.parent/'argflow_e5_4/results'
    ck = old/'train/17/B/step005000.pt'
    ref = old/'eval/17/B/banks/bank_00.jsonl.gz'
    if not ck.is_file() or not ref.is_file():
        pytest.skip('E5.4 reference checkpoint and bank needed for parity test')
    monkeypatch.setattr(sample, 'MASTER', 561210)
    monkeypatch.setattr(sample, 'BATCH', 32)
    monkeypatch.setattr(sample, 'DRAWS', 256)
    monkeypatch.setattr(sample, 'EVAL', tmp_path)
    monkeypatch.setattr(sample, 'checkpoint', lambda *args: ck)
    monkeypatch.setattr(sample, 'models', {}, raising=False)
    monkeypatch.setattr(sample, 'obs', sample.read_data(sample.OBS)[0], raising=False)
    torch.set_num_threads(1)
    out = tmp_path/'17/B'
    for name in ('banks','failures','progress'):
        (out/name).mkdir(parents=True)
    digest = sample.sha(ck)
    info = sample.run_bank(17, 'B', 0, digest, device='cpu')
    actual = out/'banks/bank_00.jsonl.gz'
    with gzip.open(ref, 'rt') as stream:
        reference = [json.loads(line) for line in islice(stream,sample.DRAWS)]
    with gzip.open(actual, 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == info['checked'] == sample.DRAWS
    for row,old in zip(rows,reference):
        assert row.pop('batch_end_seconds') > 0.
        assert row == {k:old[k] for k in ('draw','logw','log_reward','log_q','jumps','events')}
    assert info['regular_checked'] == 32 and info['top_checked'] == 3
    assert info['top_draws'] == [r['draw'] for r in sorted(rows, key=lambda r:-r['logw'])[:3]]
    # Two top histories also fall in the regular audit batch. Count them only once.
    assert info['rescored'] == 33
    assert sample.run_bank(17, 'B', 0, digest, device='cpu') == info
    with pytest.raises(ValueError):
        sample.run_bank(17, 'B', 0, digest, device='cuda')
    with pytest.raises(ValueError):
        sample.run_bank(17, 'B', 0, 'different checkpoint', device='cpu')
    with actual.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError):
        sample.run_bank(17, 'B', 0, digest, device='cpu')
