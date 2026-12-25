"""Check per-group clipping and the original global gradient cap."""
import pytest
import torch

from training.engine import clip_gradients


def gradients(values):
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(1)) for _ in values])
    for p, value in zip(model, values):
        if value is not None:
            p.grad = torch.full_like(p, value)
    groups = {"encoder": [model[0], model[1]], "policy": [model[2]], "flow": [model[3]]}
    return model, groups


def test_independent_clips_whole_groups_without_a_second_cap():
    model, groups = gradients([12, -16, 32, -6])
    total, norms = clip_gradients(model, groups, "independent", 10.)

    torch.testing.assert_close(total, torch.tensor([20., 32., 6.]).norm())
    assert {k: v.item() for k, v in norms.items()} == {"encoder": 20, "policy": 32, "flow": 6}
    clipped = torch.cat([p.grad for p in model])
    torch.testing.assert_close(clipped, torch.tensor([6., -8., 10., -6.]))
    assert clipped.norm() > 10


@pytest.mark.parametrize("limit", [10., 25., 50.])
def test_global_matches_torch(limit):
    values = [12, -16, 32, -6]
    model, groups = gradients(values)
    reference, _ = gradients(values)
    expected = torch.nn.utils.clip_grad_norm_(reference.parameters(), limit, error_if_nonfinite=True)
    total, norms = clip_gradients(model, groups, "global", limit)

    assert torch.equal(total, expected)
    assert {k: v.item() for k, v in norms.items()} == {"encoder": 20, "policy": 32, "flow": 6}
    for p, ref in zip(model, reference):
        assert torch.equal(p.grad, ref.grad)


@pytest.mark.parametrize("mode", ["global", "independent"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_gradient_raises(mode, value):
    model, groups = gradients([1, 2, 3, value])
    with pytest.raises(RuntimeError):
        clip_gradients(model, groups, mode, 10.)


@pytest.mark.parametrize("mode", ["global", "independent"])
def test_missing_and_zero_gradients(mode):
    model, groups = gradients([None, 20, None, 0])
    total, norms = clip_gradients(model, groups, mode, 10.)

    assert total.item() == 20
    assert {k: v.item() for k, v in norms.items()} == {"encoder": 20, "policy": 0, "flow": 0}
    assert model[0].grad is None and model[2].grad is None
    assert model[1].grad.item() == pytest.approx(10.)
    assert model[3].grad.item() == 0
