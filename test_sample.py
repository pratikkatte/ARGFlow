"""Frozen inference checks including replay of the archived E5.4 B proposal."""
import gzip
from itertools import islice
import json
import math
from types import SimpleNamespace

import pytest
import torch

import sample
from configuration import load_config


def test_streams_and_audit_plan():
    cfg = load_config()
    ev = cfg["evaluation"]
    assert sample.ARMS == [cfg["variant"]]
    assert sample.STEP == cfg["training"]["steps"]
    assert sample.SEEDS == cfg["seeds"]
    assert (sample.DEVICE, sample.COUNT, sample.CAP) == (ev["device"], ev["banks"], ev["cap"])
    assert (sample.DRAWS, sample.BATCH) == (ev["draws"], ev["batch"])
    streams = [(s, r) for s in sample.SEEDS for r in range(sample.COUNT)]
    for s, r in streams:
        assert sample.key(s, r) == [ev["master"], s, ev["key_step"], r]
    assert len({sample.cuda_seed(s, r) for s, r in streams}) == len(streams)
    audits = math.ceil(sample.DRAWS / (sample.BATCH * sample.STRIDE))
    assert sum(map(sample.regular, range(sample.DRAWS))) == audits * sample.BATCH
    assert sample.regular(0) and not sample.regular(sample.BATCH)


def test_menu_checks():
    states = [SimpleNamespace(menu=[1]), SimpleNamespace(menu=[1,2])]
    assert sample.menu_valid((states,), (torch.tensor([[1.,0.],[.3,.7]],dtype=torch.double).log(),))
    for invalid in ([[1.,0.],[1.,0.]], [[1.,1.],[.3,.7]], [[1.,0.],[.3,.6]]):
        assert not sample.menu_valid((states,), (torch.tensor(invalid,dtype=torch.double).log(),))


def test_final_checkpoint_protocol_with_tuned_width(monkeypatch, tmp_path):
    """A tuned CUDA configuration can be validated and scored on CPU."""
    seed, arm = sample.SEEDS[0], sample.ARMS[0]
    monkeypatch.setattr(sample, 'TRAIN', tmp_path)
    settings = sample.training_settings(seed, device='cuda')
    settings['width'] = 16
    monkeypatch.setattr(sample, 'training_settings', lambda seed, device: dict(settings,device=device))
    expected = sample.configure(settings)
    net = sample.network(expected)
    expected.update(initialized_from=None, parameters=sum(p.numel() for p in net.parameters()))
    ck = sample.checkpoint(seed, arm)
    ck.parent.mkdir(parents=True, exist_ok=True)
    (ck.parent/'config.json').write_text(json.dumps(expected))
    # A completed fit can retain the previous loader and YAML provenance.
    sources = {'config.yaml': 'a' * 64,
               'configuration.py': 'e09b4ff2fe8c10234bf7204820092ff508b54a0aa95c15c265006be790716b9a',
               'policy/__init__.py': sample.sha(sample.ROOT/'policy/__init__.py')}
    (ck.parent/'sources.json').write_text(json.dumps(sources))
    ck.parent.with_name(ck.parent.name + '.inputs.json').write_text(json.dumps(sources))
    payload = dict(step=sample.STEP, model=net.state_dict(), config=expected)
    torch.save(payload, ck)
    spec = sample.protocol(seed, arm, device='cpu')
    assert spec['device'] == 'cpu'
    assert spec['stage'] == 'final' and spec['model'] == expected
    assert spec['engines']['policy/__init__.py'] == sources['policy/__init__.py']
    assert spec['engines']['config.yaml'] == sample.sha(sample.ROOT/'config.yaml')
    settings['log_every'] += 1
    assert sample.protocol(seed, arm, device='cpu') == spec
    with pytest.raises(ValueError, match='Training source changed'):
        sample.check_training_sources({**sources, 'policy/__init__.py':'0' * 64})
    settings['lam'] = 0. if expected['lam'] else 1.
    with pytest.raises(ValueError, match="Checkpoint and registered configuration differ"):
        sample.protocol(seed, arm)
    settings['lam'] = expected['lam']
    torch.save(dict(payload, step=sample.STEP-1), ck)
    with pytest.raises(ValueError, match="Checkpoint and registered configuration differ"):
        sample.protocol(seed, arm)


def test_archived_bank_prefix(monkeypatch, tmp_path):
    # The external E5.4 archive has its own layout and random streams.
    old = sample.ROOT.parent/'argflow_e5_4/results'
    for ck in sorted(old.glob('train/*/B/step005000.pt')):
        ref = old/'eval'/ck.parent.relative_to(old/'train')/'banks/bank_00.jsonl.gz'
        if ref.is_file() and ck.parent.parent.name.isdecimal():
            break
    else:
        pytest.skip('E5.4 reference checkpoint and bank needed for parity test')
    seed, arm = int(ck.parent.parent.name), ck.parent.name
    monkeypatch.setattr(sample, 'MASTER', 561210)
    monkeypatch.setitem(sample.EVAL_SPEC, 'key_step', 5000)
    monkeypatch.setattr(sample, 'BATCH', 32)
    monkeypatch.setattr(sample, 'DRAWS', 256)
    monkeypatch.setattr(sample, 'EVAL', tmp_path)
    monkeypatch.setattr(sample, 'checkpoint', lambda *args: ck)
    monkeypatch.setattr(sample, 'models', {}, raising=False)
    monkeypatch.setattr(sample, 'obs', sample.read_data(sample.OBS)[0], raising=False)
    torch.set_num_threads(1)
    out = sample.eval_dir(seed, arm)
    for name in ('banks','failures'):
        (out/name).mkdir(parents=True)
    digest = sample.sha(ck)
    info = sample.run_bank(seed, arm, 0, digest, device='cpu')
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
    # Count draws in both the top set and the regular audit batch only once.
    assert info['rescored'] == len(set(range(sample.BATCH)) | set(info['top_draws']))
    assert sample.run_bank(seed, arm, 0, digest, device='cpu') == info
    with pytest.raises(ValueError):
        sample.run_bank(seed, arm, 0, digest, device='cuda')
    with pytest.raises(ValueError):
        sample.run_bank(seed, arm, 0, 'different checkpoint', device='cpu')
    with actual.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError):
        sample.run_bank(seed, arm, 0, digest, device='cpu')
