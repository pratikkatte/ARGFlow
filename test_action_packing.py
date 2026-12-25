"""Compare compact policy inputs and selected jumps with the public action menu."""
from collections import Counter
import math

import pytest
import torch

from environment import Action, Observation, State
from policy import Policy
from policy.features import pack


@pytest.fixture
def states():
    plain = State.initial(Observation("plain", 4, 1., 0., 0., (), ((), ())))
    initial = State.initial(Observation("sites", 14, 1., .01, .02, (.5, 10.25, 12.5),
                                        ((1, 0, 1), (0, 1, 0), (0, 0, 0))))
    split = initial.step(Action("R", 0, 1))  # Lineage 2 has no links.
    # Rejoin the ends, leaving a short middle lineage and a gapped 13-link span.
    gapped = split.step(Action("R", 3, 5)).step(Action("C", 2, 4))
    return [plain, initial, split, gapped]


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
@pytest.mark.parametrize("mutation_base", ["unit", "physical"])
@torch.no_grad()
def test_compact_menu(states, device, mutation_base):
    scale = 2.5
    with torch.random.fork_rng(devices=[]):
        model = Policy(8, 1, mutation_base=mutation_base, split_scale=scale).to(device)
    packed = pack(states, device, mutation_base=mutation_base)
    width = max(s.menu_size for s in states)
    expected = torch.full((len(states), width), -math.inf, dtype=torch.float64)
    candidates, actions, priors, bins = [], [], [], []
    offset = 0
    for row, s in enumerate(states):
        decoded = [s.action_at(i) for i in range(s.menu_size)]
        assert decoded == list(s.menu)
        counts = Counter()
        masses = []
        for col, a in enumerate(s.menu):
            assert s.selection(a) == (col, a.size)
            i, j, bid = a.i, a.j, 0
            rate = s.rate_of(a)
            if a.kind == "M":
                i = j = next(k for k, x in enumerate(s.material) if x.matches & (1 << a.i))
                if mutation_base == "unit":
                    rate = 1.
            elif a.kind == "R":
                j = i
                bid = counts[i]
                counts[i] += 1
            if bid == 0:
                candidates.append([row, "CRM".index(a.kind), offset+i, offset+j])
                priors.append(math.log(rate * (s.material[i].links if a.kind == "R" else 1)))
            actions.append([len(candidates)-1, bid, row*width+col])
            bins.append(math.log(a.size))
            masses.append(rate * a.size * (scale if a.kind == "R" else 1.))
        mass = torch.tensor(masses, dtype=torch.float64)
        expected[row, :len(mass)] = (mass / mass.sum()).log()
        offset += len(s.lineages)

    assert packed.action.device.type == device
    assert packed.action.tolist() == actions
    assert packed.candidate.tolist() == candidates
    assert packed.bin_prior.tolist() == pytest.approx(bins, abs=1e-12)
    assert packed.cand_prior.tolist() == pytest.approx(priors, abs=1e-12)
    # The zero-initialized heads yield the analytic proposal.
    logp, _ = model(states)
    torch.testing.assert_close(logp.cpu(), expected, rtol=0, atol=1e-12)


def test_long_sparse_span():
    obs = Observation("long", 2**61+4, 1., 0., 1e-19, (), ((), ()))
    state = State.initial(obs)
    packed = pack([state], "cpu")
    assert packed.bin_prior.tolist() == pytest.approx([math.log(a.size) for a in state.menu])


def test_selected_jumps(states):
    plain, initial, split, gapped = states
    for col, a in enumerate(gapped.menu):
        if a.kind == "R":
            for link in range(a.j, a.stop):
                jump = Action("R", a.i, link)
                assert gapped.index(jump) == col
                assert gapped.log_weight(jump) == pytest.approx(math.log(gapped.obs.rho/gapped.rate))
                gapped.step(jump)
    placed = initial.step(Action("M", 0))
    resolved = placed.step(Action("M", 1)).step(Action("M", 2))
    terminal = resolved.step(Action("C", 0, 1)).step(Action("C", 0, 1))
    invalid = [(plain, Action("R", 0, 1)), (initial, Action("C", 0, 1)),
               (initial, Action("C", -1, 1)), (initial, Action("M", 3)),
               (split, Action("R", 2, 1)), (split, Action("R", 3, 1)),
               (initial, Action("R", 0, 1, 4)), (initial, Action("R", 0, 1.5)),
               (placed, Action("M", 0)), (terminal, Action("R", 0, 1))]
    for s, a in invalid:
        for check in (s.index, s.log_weight, s.step):
            with pytest.raises(ValueError):
                check(a)
    with pytest.raises(ValueError):
        initial.step(next(a for a in initial.menu if a.size > 1))
