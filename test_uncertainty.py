"""Check paired TMRCA interval scores against the full biological evaluator."""

import numpy as np
import pytest

import biology
from evaluation.uncertainty import uncertainty_metrics


def project(tips, *events):
    obs = dict(name="test", length=13, genotypes=[[] for _ in range(tips)], positions=[])
    return biology.project(obs, [dict(kind=k, i=i, j=j, dt=t) for k, i, j, t in events])


def compare(truth, draws, snis):
    weights = {"direct": np.full(len(draws), 1 / len(draws)), "SNIS": np.asarray(snis, dtype=float)}
    fields = {f"{stat}_{level}" for stat in ("coverage", "width") for level in (50, 80, 90, 95)}
    fields.add("tmrca_crps")
    actual = uncertainty_metrics(truth, draws, weights)
    assert actual.keys() == weights.keys()
    for method, w in weights.items():
        expected, _ = biology.evaluate(truth, draws, w)
        assert actual[method] == pytest.approx({k: expected[k] for k in fields}, rel=1e-11, abs=1e-12)
    return actual


def test_truth_only_breakpoints_and_single_draw():
    # The three spans have ages 2, 3, 1 in genomic order. Only the first
    # three bases match the point mass at time 2.
    truth = project(2, ("R", 0, 3, .25), ("R", 2, 9, .25),
                    ("C", 0, 3, .5), ("C", 0, 2, 1.), ("C", 0, 1, 1.))
    draw = project(2, ("C", 0, 1, 2.))
    scores = compare(truth, [draw], [1.])
    assert scores["direct"]["coverage_95"] == pytest.approx(3 / 13)
    assert scores["direct"]["width_95"] == 0.
    assert scores["direct"]["tmrca_crps"] == pytest.approx(10 / 13)


def test_unequal_spans_tied_draws_and_zero_weights():
    def split(link):
        return project(3, ("R", 0, link, .25), ("C", 1, 3, .25),
                       ("C", 0, 1, .5), ("C", 0, 1, 2.))

    constant = project(3, ("C", 0, 2, 1.), ("C", 0, 1, 2.))
    truth, a, b = split(7), split(2), split(11)
    compare(truth, [a, b, constant, a, truth, b], [.1, 0., .25, .4, 0., .25])
    compare(truth, [a, b, constant], [0., 1., 0.])


def test_empirical_quantiles_at_exact_cdf_boundaries():
    # All eight direct quantile probabilities land on a CDF step. SNIS
    # places the same boundaries on different draws in the shuffled bank.
    order = np.random.default_rng(8).permutation(40)
    draws = [project(2, ("C", 0, 1, float(t + 1))) for t in order]
    weights = np.zeros(40)
    weights[::4] = [.025, .025, .05, .15, .25, .25, .15, .05, .025, .025]
    truth = project(2, ("C", 0, 1, 10.))
    scores = compare(truth, draws, weights[order])
    assert scores["direct"]["coverage_50"] == 1.
    assert scores["direct"]["width_50"] == pytest.approx(20.)


def test_time_changes_carry_across_blocks():
    # Force more than 240,000 pairwise draw values with staggered changes.
    from types import SimpleNamespace

    def times(cut):
        return SimpleNamespace(n=2, length=501, cuts=np.array([0, cut, 501]),
                               tm=np.array([[cut / 500], [2. - cut / 500]]))

    draws = [times(k) for k in range(1, 501)]
    truth = times(170)
    weights = np.arange(1., 501.)
    weights /= weights.sum()
    actual = uncertainty_metrics(truth, draws, {"SNIS": weights})["SNIS"]
    values = np.stack([np.repeat(d.tm[:, 0], np.diff(d.cuts)) for d in draws], axis=1)
    target = np.repeat(truth.tm[:, 0], np.diff(truth.cuts))
    totals = dict.fromkeys([*actual, "mse", "tmrca_mae"], 0.)
    biology._time_metrics(values[:, None, :], target[:, None], weights, 1 / 501, totals)
    assert actual == pytest.approx({k: totals[k] for k in actual}, abs=1e-12)


def test_analysis_config_matches_only_the_recorded_panel_change(tmp_path, monkeypatch):
    import study

    config = tmp_path / "config.yaml"
    monkeypatch.setattr(study, "CONFIG", config)
    monkeypatch.setitem(study.PLAN, "observation", "data/S4/test.jsonl")
    original = 'observation: "data/S4/test.jsonl"  # other S4 text\nbanks: 10\n'
    config.write_text(original)
    spec = {"engines": {"config.yaml": study.sha(config)}}
    active = original.replace("data/S4", "data/S5")
    config.write_text(active)
    assert study.analysis_sources(spec)["config.yaml"] == spec["engines"]["config.yaml"]
    assert config.read_text() == active
    config.write_text(active.replace("banks: 10", "banks: 2"))
    with pytest.raises(ValueError, match="config.yaml"):
        study.analysis_sources(spec)
