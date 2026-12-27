"""Check the trajectory second-moment surrogate independently of its implementation."""
import math
from pathlib import Path

import pytest
import torch

from configuration import configure, load_config, training_settings
from fit import training_sources
from gfn.adaptive import adaptive_loss
from gfn.ess import ess_loss
from gfn.tempering import tempered_weights
from likelihood.history import Episode
from training.engine import train


ROOT = Path(__file__).parent


def test_gradient_compares_outcomes_and_excludes_other_draws():
    q = torch.zeros(5, 2, dtype=torch.float64, requires_grad=True)
    k = torch.tensor([[0., 0.], [0., math.log(2)], [0., math.log(4)],
                      [1000., 1000.], [1000., 1000.]], dtype=torch.float64, requires_grad=True)
    v = torch.zeros_like(q, requires_grad=True)
    loss = ess_loss(q, k, v, q == 0, torch.zeros(5, dtype=torch.long), 3)
    # The last two rows are exploration and replay. Their weights must be ignored.
    assert loss.item() == pytest.approx(.5 * math.log(21/3) - math.log(2))
    loss.backward()
    expected = (1/3 - q.new_tensor([1., 4., 16.])/21)[:, None].expand(3, 2)
    torch.testing.assert_close(q.grad[:3], expected)
    assert not q.grad[3:].any()
    assert k.grad is None and v.grad is None


def test_enumerated_population_gradient():
    # Three different trajectories with proposal proportions exactly
    # represented in this batch. Compare with direct differentiation of
    # log sum(K^2 / q), including q's dependence on the logits.
    logits = torch.tensor([2., 3., 1.], dtype=torch.float64).log().requires_grad_()
    target = logits.new_tensor([.03, .25, .72])
    logq = logits.log_softmax(0)
    population = (target.square() / logq.exp()).sum().log()
    ids = [0, 0, 1, 1, 1, 2]
    q = logq[ids, None]
    val = ess_loss(q, target.log()[ids, None], torch.zeros_like(q),
                   q.isfinite(), torch.zeros(6, dtype=torch.long), 6)
    actual, = torch.autograd.grad(val, logits, retain_graph=True)
    ref, = torch.autograd.grad(population, logits)
    torch.testing.assert_close(actual, ref)


def test_grouping_padding_shift_and_equal_weights():
    q = torch.zeros(6, 2, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 0], [1, 1], [1, 0], [1, 0], [1, 0], [1, 1]], dtype=torch.bool)
    groups = torch.tensor([0, 1, 2, 0, 1, 1])
    weights = q.new_tensor([1200., -1200., 5., 1200., -1200., -1200.])
    k = torch.stack((weights, torch.zeros_like(weights)), dim=1).masked_fill(~mask, float('nan'))
    v = torch.zeros_like(q).masked_fill(~mask, float('nan'))
    for mix in (0., .5, 1.):
        loss = ess_loss(q, k, v, mask, groups, 6, mix)
        assert loss.item() == pytest.approx(0., abs=1e-12)
        grad, = torch.autograd.grad(loss, q)
        torch.testing.assert_close(grad, torch.zeros_like(q))
    k[3, 0] += 1000.
    loss = ess_loss(q, k, v, mask, groups, 6)
    loss.backward()
    assert torch.isfinite(loss) and q.grad[3, 0] < 0
    assert not q.grad[groups != 0].any() and not q.grad[~mask].any()


def test_prefix_uses_detached_successor_and_stopped_paths():
    q = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
    k = torch.zeros_like(q)
    groups = torch.zeros(2, dtype=torch.long)
    mask = torch.tensor([[True, False, False], [True, True, True]])
    # Initial flow and padded rows are irrelevant. At t=1 the longer path
    # has twice the unnormalized prefix mass. All later horizons have ratio 1.
    v = q.new_tensor([[99., 88., 77.], [-10., math.log(2), -55.]], requires_grad=True)
    loss = ess_loss(q, k, v, mask, groups, 2, .5)
    loss.backward()
    expected = torch.zeros_like(q)
    expected[:, 0] = q.new_tensor([.3, -.3]) * .5 / 4
    torch.testing.assert_close(q.grad, expected)
    assert v.grad is None


def test_one_observation_per_draw_no_comparison():
    q = torch.rand(3, 4, requires_grad=True)
    for n in [0, 1, 3]:
        loss = ess_loss(q, q.detach()+.1, q, q.isfinite(), torch.arange(3), n, .5)
        assert loss.item() == 0.
        assert not torch.autograd.grad(loss, q)[0].any()


def test_settings_and_sources(monkeypatch):
    monkeypatch.chdir(ROOT)
    base = load_config(ROOT/'configs/s4-subtb-5k.yaml')['training']
    for bad in [dict(ess_weight=-1.), dict(ess_weight=float('nan')),
                dict(ess_weight=1., ess_prefix_mix=1.01), dict(ess_prefix_mix=.1),
                dict(ess_weight=1., batch=3), dict(ess_weight=1., objective='TB')]:
        with pytest.raises(ValueError, match='ess_'):
            configure({**base, **bad})
    for name in ('subtb', 'conditional', 'ess', 'prefix', 'adaptive-ess'):
        cfg = load_config(ROOT/f'configs/s4-{name}-5k.yaml')
        settings = training_settings(17, config=cfg)
        sources = training_sources(settings, 'test')
        assert ('gfn/ess.py' in sources) == (name in ('ess','prefix'))
        assert ('gfn/conditional.py' in sources) == (name != 'subtb')
        assert ('gfn/adaptive.py' in sources) == (name == 'adaptive-ess')
        assert ('gfn/tempering.py' in sources) == (name == 'adaptive-ess')


@pytest.mark.parametrize('variant', ['prefix', 'adaptive-ess'])
def test_resume_with_replay_and_logging(tmp_path, variant):
    cfg = load_config(ROOT/f'configs/s4-{variant}-5k.yaml')
    settings = training_settings(17, config=cfg)
    settings.update(data=str(ROOT/settings['data']), steps=4, accum=2, width=8, depth=1,
                    batch=8, replay=2, capacity=8, replay_top_fraction=.5, log_every=1, save_every=1)
    if variant == 'adaptive-ess':
        settings['ess_gamma'] = .5
    old_threads = torch.get_num_threads()
    try:
        full, logs = train(dict(settings, out=str(tmp_path/'full')))
        train(dict(settings, out=str(tmp_path/'split')), stop=2)
        resumed, repeated = train({}, resume=tmp_path/'split/latest.pt')
        torch.testing.assert_close(full.state_dict(), resumed.state_dict(), rtol=0, atol=0)
        assert logs[-1]['replayed'] == 4
        assert logs[-1]['ess_loss'] == repeated[-1]['ess_loss'] > 0.
        for row, restored in zip(logs, repeated, strict=True):
            if variant == 'adaptive-ess':
                assert 0 < row['ess_beta'] == restored['ess_beta'] <= 1.
                fresh = row['fresh'] / settings['accum']
                assert .5 * fresh <= row['ess_tempered'] == restored['ess_tempered'] <= fresh
            else:
                assert 'ess_beta' not in row and 'ess_tempered' not in row
            assert row['loss'] == pytest.approx(row['subtb_loss'] +
                    settings['conditional_weight'] * row['conditional_kl'] +
                    settings['ess_weight'] * row['ess_loss'])
    finally:
        torch.set_num_threads(old_threads)


def test_adaptive_panel_weighting_and_shift_invariance():
    # In panel a, beta=1/2 makes p=(1/4,3/4) and ESS=1.6 exactly.
    # Panel b has equal weights and c has only one draw.
    draws = [Episode(obs, (), 0., 0.) for obs in 'abacbb']
    q = torch.zeros(7, 1, dtype=torch.float64, requires_grad=True)
    weights = q.new_tensor([0., 0., math.log(3), 0., 0., 0., 1000.])
    for shift in (0., 1200.):
        offsets = q.new_tensor([1., -1., 1., 0., -1., -1., 0.]) * shift
        loss, beta, ess = adaptive_loss(q, (weights + offsets)[:, None], q.isfinite(), draws, .8)
        assert beta == pytest.approx((2 * .5 + 3) / 5)
        assert ess == pytest.approx((2 * 1.6 + 3 * 3) / 5)
        assert loss.item() == pytest.approx((math.log(2) - math.log(3)/2) * 2/5)
        grad, = torch.autograd.grad(loss, q)
        torch.testing.assert_close(grad[:, 0], q.new_tensor([.1, 0., -.1, 0., 0., 0., 0.]))


def test_adaptive_degenerate_cases():
    q = torch.zeros(2, 1, dtype=torch.float64, requires_grad=True)
    k = q.new_tensor([[0.], [1000.]])
    a, b = (Episode(obs, (), 0., 0.) for obs in 'ab')
    for paths in ([], [a], [a, b]):
        loss, beta, ess = adaptive_loss(q, k, q.isfinite(), paths, .5)
        assert (loss.item(), beta, ess) == (0., 0., 0.)
        assert not torch.autograd.grad(loss, q)[0].any()
    for target, expected_beta in [(k, 0.), (q.detach(), 1.)]:
        loss, beta, ess = adaptive_loss(q, target, q.isfinite(), [a, a], 1.)
        assert (loss.item(), beta, ess) == (0., expected_beta, 2.)
        assert not torch.autograd.grad(loss, q)[0].any()
    with pytest.raises(ValueError):
        adaptive_loss(q, k, q.isfinite(), [a, Episode('a', (), 0., 0., 'proposal')], .5)


def test_adaptive_untempered_matches_full_trajectory_loss():
    q = torch.zeros(3, 1, dtype=torch.float64, requires_grad=True)
    k = q.new_tensor([[0.], [.01], [.02]])
    paths = [Episode('panel', (), 0., 0.)] * 3
    loss, beta, ess = adaptive_loss(q, k, q.isfinite(), paths, .5)
    assert beta == 1. and ess > 2.99
    reference = ess_loss(q, k, q, q.isfinite(), torch.zeros(3, dtype=torch.long), 3)
    torch.testing.assert_close(loss, reference, rtol=1e-11, atol=1e-15)
    torch.testing.assert_close(torch.autograd.grad(loss, q)[0], torch.autograd.grad(reference, q)[0])


@pytest.mark.parametrize('device', [
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='CUDA hardware required'))])
@pytest.mark.parametrize('n', [128, 96])
def test_adaptive_s6_fresh_only_gradient(device, n):
    """S6 warmup and replay, including transposed scores and masked padding."""
    weights = [-1200. + i for i in range(n)]
    draws = [Episode('panel', (), w - 2., -2.) for w in weights]
    valid = torch.arange(19)[:, None] <= torch.arange(128) % 19
    scores = torch.full(valid.shape, -.5, dtype=torch.float64).masked_fill(~valid, torch.nan)
    target = scores.clone()
    target[0] += target.new_tensor(weights + [1000.] * (128 - n))
    q = scores.to(device).T.requires_grad_()
    k = target.to(device).T.requires_grad_()
    mask = valid.to(device).T

    loss, beta, ess = adaptive_loss(q, k, mask, draws, .1)
    assert 0. < beta < 1.
    assert .1 * n <= ess <= .1 * n + 1.e-8
    p = (2 * beta * q.new_tensor(weights)).softmax(0)
    assert 1. / p.square().sum().item() == pytest.approx(ess)
    expected = (1/n - p)[:, None] * mask[:n]
    loss.backward()
    torch.testing.assert_close(q.grad[:n], expected, rtol=1e-12, atol=1e-12)
    assert k.grad is None
    assert not q.grad[n:].any() and not q.grad[~mask].any()


def test_adaptive_settings():
    settings = training_settings(17, config=load_config(ROOT/'configs/s4-adaptive-ess-5k.yaml'))
    assert settings['ess_weight'] > 0 and 0 < settings['ess_gamma'] <= 1
    for bad in [dict(ess_gamma=-.1), dict(ess_gamma=1.1), dict(ess_gamma=float('nan')),
                dict(ess_prefix_mix=.1), dict(ess_weight=0.)]:
        with pytest.raises(ValueError, match='ess_'):
            configure({**settings, **bad})
    for invalid in ([], [[1.]], [0., float('inf')], [float('nan')]):
        with pytest.raises(ValueError):
            tempered_weights(invalid, .1)
    for gamma in (0., -.1, 1.1, float('nan')):
        with pytest.raises(ValueError):
            tempered_weights([1., 2.], gamma)
