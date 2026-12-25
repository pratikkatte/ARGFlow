"""Check sparse S4 scores and cross-seed pairing against the full E5 evaluator."""

import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import biology
import bio_scale
from bio_scale import OBS, TRUTH, digest, evaluate, score_bank


def compare(truth, draws, w):
    got, arrays = evaluate(truth, draws, w)
    expected, original = biology.evaluate(truth, draws, w)
    assert set(got) == {k for k in expected if not k.startswith(('coverage_', 'width_', 'tmrca_crps'))}
    assert set(arrays) == set(original)
    for key in got:
        np.testing.assert_allclose(got[key], expected[key], rtol=1e-11, atol=1e-11, err_msg=key)
    for key in arrays:
        np.testing.assert_allclose(arrays[key], original[key], rtol=1e-11, atol=1e-11, err_msg=key)


def project(tips, actions):
    obs = dict(name='test', length=4, genotypes=[[] for _ in range(tips)], positions=[])
    events = [dict(kind=k, i=i, j=j, dt=t, mutations=[]) for k, i, j, t in actions]
    return biology.project(obs, events)


def test_irregular_local_trees_and_duplicate_links():
    x = project(3, [('C', 0, 1, 1.), ('C', 0, 1, 2.)])
    y = project(3, [('R', 0, 1, .25), ('C', 1, 3, .25), ('C', 0, 1, .5), ('C', 0, 1, 2.)])
    z = project(3, [('C', 0, 2, 2.), ('C', 0, 1, 2.)])
    d = project(3, [('R', 0, 1, .1), ('R', 0, 1, .1), ('C', 1, 2, .1),
                    ('C', 1, 2, .1), ('C', 1, 2, .6), ('C', 0, 1, 2.)])
    compare(y, [x, y, z, d], [.1, .2, .3, .4])
    compare(y, [x, d], [1., 0.])
    compare(x, [y, d], [.99, .01])


def test_only_merger_age_changes():
    x = project(2, [('C', 0, 1, 3.)])
    y = project(2, [('R', 0, 1, 1.), ('C', 0, 1, 2.), ('C', 0, 1, 2.)])
    compare(x, [y, x], [.75, .25])
    compare(y, [x], [1.])


def test_s4():
    obs, truth = json.loads(OBS.read_text()), json.loads(TRUTH.read_text())
    x = biology.project(obs, truth['events'])
    y = biology.project(obs, [dict(e, dt=e['dt'] * 1.3) for e in truth['events']])
    compare(x, [x, y], [.02, .98])


@pytest.mark.parametrize('w', [[.7], [float('nan')], [-.25, 1.25], [1., 1.]])
def test_bad_weights(w):
    x = project(2, [('C', 0, 1, 3.)])
    with pytest.raises(ValueError):
        evaluate(x, [x] * len(w), w)


@pytest.fixture
def scratch():
    with TemporaryDirectory(dir=bio_scale.HERE) as workdir:
        yield Path(workdir)


def make_bank(root, seed, arm, rep):
    actual = json.loads(TRUTH.read_text())
    bank = root / 'banks' / f'bank_{rep:02d}.jsonl.gz'
    bank.parent.mkdir(parents=True)
    with gzip.open(bank, 'wt') as f:
        for i, ratio in enumerate([1., 4.]):
            events = [dict(e, dt=e['dt'] * (1+i)) for e in actual['events']]
            print(json.dumps(dict(draw=i, events=events, logw=np.log(ratio),
                                  log_reward=np.log(ratio), log_q=0.)), file=f)
    key = [561210, seed, 5000, rep]
    checkpoint = f'{seed}-{arm}'
    marker = bank.parent / f'bank_{rep:02d}.json'
    marker.write_text(json.dumps(dict(rep=rep, checked=2, sha256=digest(bank), key=key,
                                      arm=arm, seed=seed, checkpoint=checkpoint)))
    return bank, key, checkpoint


def test_bank_alignment_recovery_and_checksum(scratch):
    obs, actual = json.loads(OBS.read_text()), json.loads(TRUTH.read_text())
    truth = biology.project(obs, actual['events'])
    out = scratch / 'bio'
    out.mkdir()
    bank, key, checkpoint = make_bank(scratch, 27, 'B', 1)
    args = (out, bank, obs, truth, 27, 'B', 1, {'test':'key'}, key, checkpoint, 2)
    rows = score_bank(*args)
    assert [(r['seed'], r['arm'], r['method']) for r in rows] == [(27,'B','B'), (27,'B','C')]
    assert rows[0]['branch_relative_error'] == pytest.approx(0.5)
    assert rows[1]['branch_relative_error'] == pytest.approx(0.8)
    assert score_bank(*args)==rows
    (out/'B_1_2.npz').write_bytes(b'malformed')
    assert score_bank(*args)==rows
    with np.load(out/'B_1_2.npz') as d:
        np.testing.assert_allclose(d['tmrca'], d['true_tmrca'] * 1.5)
    for index, bad in [(4, 17), (5, 'A'), (8, key+[0]), (9, 'other'), (10, 3)]:
        with pytest.raises(ValueError, match='Invalid sampling manifest'):
            score_bank(*args[:index], bad, *args[index+1:])
    with pytest.raises(ValueError, match='Inputs changed'):
        score_bank(*args[:7], {'test': 'changed'}, *args[8:])


def test_paired_banks_two_workers_and_protocol_integrity(scratch, monkeypatch):
    monkeypatch.setattr(bio_scale, 'SEEDS', (17, 27))
    monkeypatch.setattr(bio_scale, 'REPS', 1)
    monkeypatch.setattr(bio_scale, 'N', 2)
    for seed in bio_scale.SEEDS:
        for arm in bio_scale.ARMS:
            root = scratch / 'eval' / str(seed) / arm
            bank, key, checkpoint = make_bank(root, seed, arm, 0)
            spec = dict(truth=digest(TRUTH), observation=digest(OBS), prefixes=[2],
                        keys=[key], checkpoint=checkpoint, arm=arm, seed=seed,
                        model={'seed':seed}, stage='final', step=bio_scale.PLAN['updates'])
            (root / 'protocol.json').write_text(json.dumps(spec))
    bio_scale.score_all(scratch, wait=False, workers=2)
    with (scratch / 'final_biology.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert [(int(r['seed']), r['arm'], r['method']) for r in rows] == [
        (s, a, m) for s in bio_scale.SEEDS for a in bio_scale.ARMS for m in 'BC']
    for seed in bio_scale.SEEDS:
        for arm in bio_scale.ARMS:
            path = scratch / 'eval' / str(seed) / arm / 'bio' / 'metrics.csv'
            with path.open() as f:
                assert list(csv.DictReader(f)) == [
                    r for r in rows if int(r['seed']) == seed and r['arm'] == arm]
    for change in (dict(model={'seed':7}), dict(seed=7), dict(arm='A'),
                   dict(keys=[[561210, 27, 5000, 1]]), dict(truth='other'),
                   dict(stage='unexpected'), dict(step=-1)):
        (root / 'protocol.json').write_text(json.dumps(dict(spec, **change)))
        with pytest.raises(ValueError, match='Sampler protocol differs'):
            bio_scale.protocol(root, 27, 'B')


def test_wait_requires_completion_marker_and_stops_on_failure(scratch):
    partial = scratch / 'eval/17/B/banks/bank_00.jsonl.gz'
    partial.parent.mkdir(parents=True)
    partial.touch()
    with pytest.raises(FileNotFoundError, match='Waiting for 100 complete banks'):
        bio_scale.score_all(scratch, wait=False, workers=2)
    failure = scratch / 'eval/17/B/failures/0.json'
    failure.parent.mkdir()
    failure.write_text('{}')
    with pytest.raises(RuntimeError, match='Sampling reported a failure'):
        bio_scale.score_all(scratch, wait=True, workers=2)
    assert not (scratch / 'final_biology.csv').exists()
