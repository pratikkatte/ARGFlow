"""Regression tests for starting a fresh fit from a simulated-data policy."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from configuration import load_config, training_settings
from training import network, read_checkpoint
from training.engine import train


@pytest.fixture
def settings(tmp_path):
    profile = load_config(Path(__file__).parent / 'configs/s6-snp-rolling.yaml')
    cfg = training_settings(1, device='cpu', out=tmp_path / 'warm', config=profile)
    # A tiny synthetic observation for deterministic training and replay tests.
    panel = tmp_path / 'fixture.jsonl'
    panel.write_text(json.dumps(dict(name='fixture', length=2, ne=10000., mu=1e-5,
                                     r=1e-6, positions=[.25], genotypes=[[1], [1], [0]])) + '\n')
    cfg.update(data=str(panel), rollout_backend='sparse', compact_traces=False,
               batch=4, replay=1, capacity=4, ess_window=4, steps=2, decay_steps=2,
               log_every=1, snapshot_every=1, save_every=1)
    return cfg


def simulated_checkpoint(settings):
    torch.manual_seed(781)
    weights = network(settings).state_dict()
    weights['event.2.bias'][0] = .3
    weights['flow_head.2.bias'].fill_(99.)  # Deliberately incompatible continuation value.
    return dict(kind='s6_policy_pretrain', config=settings.copy(), model=weights, step=12)


def test_transfer_is_weights_only_and_resume_is_self_contained(tmp_path, settings):
    path = tmp_path / 'pretrain.pt'
    source = simulated_checkpoint(settings)
    torch.save(source, path)
    warm = Path(settings['out'])
    scratch = tmp_path / 'scratch'
    train(dict(settings, out=str(scratch)))
    train(settings, initial_policy=path, stop=1)
    initial = read_checkpoint(warm / 'step000000.pt')
    baseline = read_checkpoint(scratch / 'step000000.pt')
    assert baseline['config']['initialized_from'] is None
    provenance = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), step=12)
    assert initial['config']['initialized_from'] == provenance
    for name, tensor in initial['model'].items():
        expected = baseline if name.startswith('flow') else source
        assert torch.equal(tensor, expected['model'][name]), name
    recovery = warm / 'latest.pt'
    first = read_checkpoint(recovery)
    assert first['scheduler']['last_epoch'] == first['step'] == 1
    assert first['replay']['seen'] == settings['batch']
    with pytest.raises(ValueError, match='resume'):
        train({}, resume=recovery, initial_policy=path)
    uninterrupted, _ = train(dict(settings, out=str(tmp_path / 'uninterrupted')), initial_policy=path)
    path.unlink()
    resumed, _ = train({}, resume=recovery)
    assert read_checkpoint(recovery)['config']['initialized_from'] == provenance
    for name, tensor in resumed.state_dict().items():
        assert torch.equal(tensor, uninterrupted.state_dict()[name]), name


@pytest.mark.parametrize('issue', ['kind', 'snp_bins', 'split_scale', 'missing', 'nan', 'shape'])
def test_rejects_incompatible_weights_before_creating_fit(tmp_path, settings, issue):
    source = simulated_checkpoint(settings)
    if issue == 'kind':
        del source['kind']
    elif issue in ('snp_bins', 'split_scale'):
        source['config'][issue] = False if issue == 'snp_bins' else 1.
    elif issue == 'missing':
        del source['model']['choices.weight']
    elif issue == 'nan':
        source['model']['choices.weight'].fill_(float('nan'))
    else:
        source['model']['choices.weight'] = torch.zeros(2, 1)
    path = tmp_path / 'invalid.pt'
    torch.save(source, path)
    with pytest.raises(ValueError, match='policy'):
        train(settings, initial_policy=path)
    assert not Path(settings['out']).exists()
