"""Check the trajectory second-moment surrogate independently of its implementation."""
import math
from pathlib import Path

import pytest
import torch

from configuration import configure, load_config, training_settings
from fit import training_sources
from gfn.ess import ess_loss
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
    for name in ('subtb','conditional','ess','prefix'):
        cfg = load_config(ROOT/f'configs/s4-{name}-5k.yaml')
        settings = training_settings(17, config=cfg)
        sources = training_sources(settings, 'test')
        assert ('gfn/ess.py' in sources) == (name in ('ess','prefix'))
        assert ('gfn/conditional.py' in sources) == (name != 'subtb')


@pytest.mark.parametrize('variant', ['prefix', 'rolling'])
def test_resume_with_replay_and_logging(tmp_path, variant):
    cfg = load_config(ROOT/f'configs/s4-{variant}-5k.yaml')
    settings = training_settings(17, config=cfg)
    settings.update(data=str(ROOT/settings['data']), steps=4, accum=2, width=8, depth=1,
                    capacity=8, replay_top_fraction=.5, log_every=1, save_every=1)
    if variant == 'rolling':
        settings['ess_window'] = 8
    old_threads = torch.get_num_threads()
    try:
        full, logs = train(dict(settings, out=str(tmp_path/'full')))
        train(dict(settings, out=str(tmp_path/'split')), stop=2)
        resumed, repeated = train({}, resume=tmp_path/'split/latest.pt')
        torch.testing.assert_close(full.state_dict(), resumed.state_dict(), rtol=0, atol=0)
        assert logs[-1]['replayed'] == 4
        assert logs[-1]['ess_loss'] == repeated[-1]['ess_loss'] > 0.
        if variant == 'rolling':
            assert logs[-1]['ess_scale'] == repeated[-1]['ess_scale'] > 0.
        for row in logs:
            assert row['loss'] == pytest.approx(row['subtb_loss'] +
                    settings['conditional_weight'] * row['conditional_kl'] +
                    settings['ess_weight'] * row['ess_loss'])
    finally:
        torch.set_num_threads(old_threads)


def test_rolling_scale_and_group_gradient():
    from types import SimpleNamespace
    from gfn.rolling import rolling_loss, window_scale

    def path(obs, w, source='policy'):
        return SimpleNamespace(source=source, obs=obs, log_reward=math.log(w), log_behavior=0.)
    draws = [path('a', 1), path('b', 100), path('a', 3), path('c', 50)]
    past = [path('a', 3), path('b', 1000), path('a', 1),
            path('a', 1), path('a', 1000, source='proposal')]
    q = torch.zeros(6, 1, dtype=torch.float64, requires_grad=True)
    k = q.new_tensor([p.log_reward for p in draws+past[:2]])[:,None]
    # Window of 4 excludes the oldest "a". Both "b" and "c" are singletons.
    loss, scale = rolling_loss(q, k, q, q.isfinite(), draws, past, 4)
    assert scale == pytest.approx((10/2)/(12/4))
    loss.backward()
    expected = q.new_tensor([.4, 0., -.4, 0., 0., 0.]) * scale
    torch.testing.assert_close(q.grad[:,0], expected)
    assert window_scale([42.], []) == 1.
    assert window_scale([1000.]*6, [1000.]*256) == pytest.approx(1.)
    assert window_scale([1000.]*6, [-1000.]*256) == pytest.approx(262/6)
    assert window_scale([-1000.]*6, [1000.]*256) == 0.


@pytest.mark.parametrize('device', [
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='CUDA hardware required'))])
@pytest.mark.parametrize('n', [128, 96])
def test_single_panel_rolling_matches_grouped_ess(device, n):
    """S6 warmup and replay, including transposed scores and masked padding."""
    from gfn.rolling import rolling_loss, window_scale
    from likelihood.history import Episode

    def path(weight, obs='panel', source='policy'):
        return Episode(obs, (), weight - 2., -2., source)

    weights = [-1200. + (i % 13) / 4 for i in range(n)]
    draws = [path(w) for w in weights]
    history = [] if n == 128 else [-1199.] * 4094
    # Exclude the oldest draw, a different observation and an exploration row.
    past = [] if not history else [
        path(1000.), path(1000., obs='other'), path(1000., source='proposal'),
        *[path(w, obs=''.join(('pan', 'el'))) for w in history]]
    valid = torch.arange(19)[:, None] <= torch.arange(128) % 19
    scores = torch.full(valid.shape, -.5, dtype=torch.float64).masked_fill(~valid, torch.nan)
    target = scores.clone()
    target[0] += target.new_tensor(weights + [1000.] * (128 - n))
    q = scores.to(device).T.requires_grad_()
    k = target.to(device).T.requires_grad_()
    v = torch.full_like(q, torch.nan, requires_grad=True)
    mask = valid.to(device).T

    loss, scale = rolling_loss(q, k, v, mask, draws, past, 4096)
    expected_scale = window_scale(weights, history)
    groups = torch.zeros(128, dtype=torch.long, device=device)
    expected = expected_scale * ess_loss(q, k, v, mask, groups, n)
    assert scale == pytest.approx(expected_scale)
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    grad, = torch.autograd.grad(expected, q)
    loss.backward()
    torch.testing.assert_close(q.grad, grad, rtol=1e-12, atol=1e-12)
    assert k.grad is None and v.grad is None
    assert not q.grad[n:].any() and not q.grad[~mask].any()


def test_rolling_settings(monkeypatch):
    monkeypatch.chdir(ROOT)
    settings = training_settings(17, config=load_config(ROOT/'configs/s4-rolling-5k.yaml'))
    assert 'gfn/rolling.py' in training_sources(settings, 'test')
    for bad in [dict(ess_window=-1), dict(ess_window=257), dict(ess_weight=0.),
                dict(ess_prefix_mix=.1), dict(replay_mode='reservoir'), dict(replay=0)]:
        with pytest.raises(ValueError, match='ess_window'):
            configure({**settings, **bad})
