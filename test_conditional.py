"""Tests for physical event reordering and conditional forward KL."""
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from configuration import configure, load_config, training_settings
from environment import Action, Observation, State
from gfn.conditional import conditional_loss, pair_kl, swapped_pair
from likelihood.history import Episode
from policy import Policy
from training.engine import train


ROOT = Path(__file__).parent


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7913)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


def initial(snp=False):
    obs = Observation('test', 31, 1., .05, .025, (10.2, 25.4),
                      ((1, 0), (0, 1), (0, 0), (0, 0)))
    return State.initial(obs, snp_bins=snp)


def test_identities_and_legality():
    s = initial()
    r, c, m = Action('R', 1, 12), Action('C', 2, 3), Action('M', 0)
    # Recombination removes row 1, so the original pair (2,3) becomes (1,2).
    assert swapped_pair(s, r, Action('C', 1, 2)) == (c, r)
    assert swapped_pair(s, c, r) == (r, Action('C', 1, 2))
    assert swapped_pair(s, r, Action('R', 2, 19)) == (Action('R', 3, 19), r)
    assert swapped_pair(s, m, r) == (r, m)
    assert swapped_pair(s, m, Action('M', 1)) == (Action('M', 1), m)
    # The split creates rows 3 and 4. Neither can move before its creation.
    assert swapped_pair(s, r, Action('C', 3, 4)) is None
    assert swapped_pair(s, r, Action('R', 3, 3)) is None
    # M removes the last constraint on this merge. Reversing is illegal.
    assert swapped_pair(s, m, Action('C', 0, 2)) is None
    bare = State.initial(Observation('bare', 3, 1., 0., 0., (), ((),)*4))
    assert swapped_pair(bare, Action('C', 0, 2), Action('C', 0, 1)) == (
        Action('C', 1, 3), Action('C', 0, 1))


def test_forward_kl_shift_gradient_and_direction():
    target = torch.tensor([[.75, .25]], dtype=torch.double).log().requires_grad_()
    q = torch.tensor([[.1, .9]], dtype=torch.double).log().requires_grad_()
    loss = pair_kl(target - 1500, q + 1200)
    assert loss.item() == pytest.approx(.75*math.log(7.5) + .25*math.log(.25/.9))
    assert pair_kl(target, target-123.).item() == pytest.approx(0, abs=1e-12)
    loss.sum().backward()
    torch.testing.assert_close(q.grad, q.exp() - target.exp())
    assert target.grad is None


@pytest.mark.parametrize('snp', [False, True])
def test_two_orders_score_physical_links_and_do_not_train_flow(snp):
    model = Policy(8, 1, snp_bins=snp)
    model.event[-1].reset_parameters()
    model.breakpoint.reset_parameters()
    s = initial(snp)
    m, r = Action('M', 0), Action('R', 2, 14)
    p = Episode(s.obs, (r, m), 0., 0., 'policy')
    assert s.selection(r)[1] > 1
    def score(state, a):
        col, width = state.selection(a)
        return model([state])[0][0, col] - math.log(width)
    q = torch.stack([score(s, r), score(s.step(r), m)])[None, :]
    k = q.new_tensor([[s.log_weight(r), s.step(r).log_weight(m)]])
    val, n = conditional_loss(model, [p], q, k, pairs=8, chunk=1, rng=np.random.default_rng(1))
    # The common numerator rho * kappa cancels between the two orders.
    prob = s.step(m).rate / (s.step(m).rate + s.step(r).rate)
    assert prob != .5
    alt = score(s, m) + score(s.step(m), r)
    logits = torch.stack([q.sum(), alt])
    target = q.new_tensor([prob, 1-prob])
    torch.testing.assert_close(val, (target * (target.log() - logits.log_softmax(0))).sum())
    assert n == 1
    val.backward()
    assert model.event[-1].weight.grad.abs().sum() > 0
    assert all(t.grad is None for t in model.flow_head.parameters())


def test_no_pairs_is_zero():
    s = initial()
    episode = Episode(s.obs, (Action('R', 0, 4), Action('C', 3, 4)), 0., 0., 'policy')
    q = torch.zeros(1, 2)
    val, n = conditional_loss(Policy(8, 1), [episode], q, q, pairs=4, chunk=8,
                              rng=np.random.default_rng(1))
    assert val.item() == n == 0


def test_configuration():
    settings = load_config(ROOT/'configs/s4-subtb.yaml')['training']
    for bad in [{'conditional_weight': -1}, {'conditional_weight': float('inf')},
                {'conditional_pairs': 1.5}, {'conditional_pairs': 0}]:
        with pytest.raises(ValueError, match='conditional_'):
            configure({**settings, **bad})


def test_resume_replay_and_zero_weight(tmp_path):
    cfg = load_config(ROOT/'configs/s4-subtb.yaml')
    settings = training_settings(17, config=cfg)
    settings.update(data=str(ROOT/settings['data']), width=8, depth=1, steps=4,
                    accum=2, batch=3, capacity=6, replay=1, log_every=1, save_every=2,
                    objective='ConditionalSubTB', conditional_pairs=4, conditional_weight=10.)
    def fit(name, **overrides):
        return train({**settings, 'out':str(tmp_path/name), **overrides})
    model, rows = fit('full')
    assert rows[-1]['replayed'] == 2
    for r in rows:
        assert 0 < r['conditional_pairs'] <= 24
        assert r['loss'] == pytest.approx(r['subtb_loss']+10*r['conditional_kl'])
    train(dict(settings, out=str(tmp_path/'part')), stop=2)
    resumed, logs = train({}, resume=tmp_path/'part/latest.pt')
    assert logs[-1]['conditional_kl'] == rows[-1]['conditional_kl']
    torch.testing.assert_close(resumed.state_dict(), model.state_dict(), rtol=0, atol=0)
    base, _ = fit('base', objective='SubTB')
    zero, _ = fit('zero', conditional_weight=0.)
    torch.testing.assert_close(base.state_dict(), zero.state_dict(), rtol=0, atol=0)
    assert any(not torch.equal(a,b) for a,b in zip(base.parameters(), model.parameters()))
