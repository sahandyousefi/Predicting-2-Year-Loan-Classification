import numpy as np
import pandas as pd
import pytest

from credit_risk.config import CostConfig
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.explain.fairness_mitigation import (
    _threshold_for_rate,
    apply_thresholds,
    decision_summary,
    floor_thresholds,
    mitigation_study,
    parity_thresholds,
    reweighing_weights,
)


@pytest.fixture
def biased():
    rng = np.random.default_rng(0)
    n = 6000
    g = np.where(rng.uniform(size=n) < 0.3, "young", "old")
    p = np.clip(rng.beta(2, 8, n) + np.where(g == "young", 0.15, 0.0), 0, 1)
    y = (rng.uniform(size=n) < p).astype(int)
    return y, p, g


def test_reweighing_makes_outcome_independent_of_group(biased):
    y, _, g = biased
    w = reweighing_weights(g, y)
    frame = pd.DataFrame({"y": y, "g": g, "w": w})
    rates = frame.groupby("g").apply(lambda d: np.average(d["y"], weights=d["w"]))
    assert rates.max() - rates.min() < 1e-9
    assert np.isclose(w.mean(), 1.0)


def test_threshold_for_rate_hits_share():
    p = np.linspace(0.01, 0.99, 100)
    for rate in [0.0, 0.25, 0.5, 1.0]:
        assert (p < _threshold_for_rate(p, rate)).mean() == pytest.approx(rate)


def test_floor_meets_four_fifths_in_sample(biased):
    y, p, g = biased
    base = 0.2
    thresholds = floor_thresholds(y, p, g, base, ratio=0.8)
    approved = apply_thresholds(p, g, thresholds, base)
    rates = pd.Series(approved).groupby(g).mean()
    assert rates.min() / rates.max() >= 0.8
    assert thresholds["old"] == base
    assert thresholds["young"] > base


def test_floor_on_good_approval(biased):
    y, p, g = biased
    thresholds = floor_thresholds(y, p, g, 0.2, metric="good_approval", ratio=0.95)
    approved = apply_thresholds(p, g, thresholds, 0.2)
    goods = y == 0
    rates = pd.Series(approved[goods]).groupby(g[goods]).mean()
    assert rates.min() / rates.max() >= 0.95


def test_parity_equalizes_rates(biased):
    y, p, g = biased
    thresholds = parity_thresholds(y, p, g, CostConfig())
    approved = apply_thresholds(p, g, thresholds, 1.0)
    rates = pd.Series(approved).groupby(g).mean()
    assert rates.max() - rates.min() < 0.01


def test_invalid_metric(biased):
    y, p, g = biased
    with pytest.raises(ValueError):
        floor_thresholds(y, p, g, 0.2, metric="tpr")


def test_decision_summary_values():
    cost = CostConfig(lgd=0.5, ead=1.0, margin=0.1)
    y = np.array([0, 1, 0, 0])
    approved = np.array([True, True, False, True])
    g = np.array(["a", "a", "b", "b"])
    out = decision_summary(y, approved, g, cost)
    assert out["profit_per_applicant"] == pytest.approx((0.1 - 0.5 + 0.1) / 4)
    assert out["min_disparate_impact"] == pytest.approx(0.5)
    assert out["max_equal_opportunity_gap"] == pytest.approx(0.5)


def test_mitigation_study_on_synthetic_data():
    df = make_synthetic(SyntheticSpec(n=6000, base_rate=0.15, seed=1))
    table = mitigation_study(df, CostConfig()).set_index("strategy")
    assert table.loc["single cut-off", "profit_cost"] == 0
    assert table.loc["reweighing"].notna().all()
    base_di = table.loc["single cut-off", "min_disparate_impact"]
    for name in ["four-fifths floor", "demographic parity"]:
        assert table.loc[name, "min_disparate_impact"] > base_di


def test_cli_fairness_mitigation(capsys):
    from credit_risk.cli import main

    assert main(["fairness-mitigation", "--n", "3000"]) == 0
    assert "four-fifths floor" in capsys.readouterr().out
