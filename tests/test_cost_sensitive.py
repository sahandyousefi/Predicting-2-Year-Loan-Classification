import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.cost_sensitive import (
    applicant_costs,
    best_global_cutoff,
    breakeven,
    cost_sensitive_study,
    fit_scores,
    misclassification_cost,
    realized_profit,
    strategy_weights,
)
from credit_risk.features.engineering import FEATURE_COLUMNS, build_xy


@pytest.fixture(scope="module")
def df():
    return make_synthetic(SyntheticSpec(n=6000, base_rate=0.15, seed=9))


def _costs(lgd, ead, margin=0.08):
    n = len(lgd)
    return pd.DataFrame({"ead": ead, "lgd": lgd, "margin": np.full(n, margin)})


def test_applicant_costs(df):
    costs = applicant_costs(df)
    assert costs["ead"].between(1000, 50000).all()
    assert set(costs["lgd"].unique()) <= {0.25, 0.55}
    secured = df["real_estate"] > 0
    assert (costs.loc[secured, "lgd"] == 0.25).all()
    assert breakeven(costs).max() == pytest.approx(0.08 / 0.33)
    assert breakeven(costs).min() == pytest.approx(0.08 / 0.63)


def test_profit_and_costs_on_known_rows():
    costs = _costs(np.array([0.5, 0.5, 0.25]), np.array([1000.0, 2000.0, 4000.0]))
    y = np.array([0, 1, 1])
    approve = np.array([True, True, False])
    assert realized_profit(y, approve, costs).tolist() == [80.0, -1000.0, 0.0]
    assert misclassification_cost(y, costs).tolist() == [80.0, 1000.0, 1000.0]


def test_strategy_weights():
    costs = _costs(np.array([0.5, 0.5, 0.5, 0.5]), np.array([1.0, 1.0, 2.0, 2.0]))
    y = np.array([1, 0, 1, 0])
    assert strategy_weights("applicant_cutoff", y, costs) is None
    w = strategy_weights("class_weight", y, costs)
    assert w[0] / w[1] == pytest.approx(0.5 / 0.08)
    assert np.allclose(
        strategy_weights("example_weight", y, costs), [0.5, 0.08, 1.0, 0.16]
    )
    y_imb = np.array([1, 0, 0, 0])
    b = strategy_weights("balanced", y_imb, costs)
    assert b[y_imb == 1].sum() == pytest.approx(b[y_imb == 0].sum())
    with pytest.raises(ValueError):
        strategy_weights("focal", y, costs)


def test_global_cutoff_on_separable_scores():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.05, 0.1, 0.2, 0.6, 0.9])
    costs = _costs(np.full(5, 0.5), np.full(5, 1000.0))
    cut = best_global_cutoff(y, p, costs)
    assert 0.2 < cut <= 0.6


def test_cost_weights_reproduce_the_breakeven_decision(df):
    X, y = build_xy(df)
    X, y = X[FEATURE_COLUMNS], y.to_numpy()
    costs = _costs(np.full(len(y), 0.45), np.full(len(y), 1000.0))
    (p,) = fit_scores("logistic", X, y, None, [X])
    (q,) = fit_scores("logistic", X, y, strategy_weights("class_weight", y, costs), [X])
    agree = (p < breakeven(costs)) == (q < 0.5)
    assert agree.mean() > 0.97
    assert q.mean() > y.mean() + 0.1


def test_study_tables(df):
    result = cost_sensitive_study(df, models=("logistic",), n_boot=50, seed=1)
    summary = result.summary.set_index("strategy")
    assert len(summary) == 5
    assert summary.loc["applicant_cutoff", "ece"] < 0.05
    assert summary.loc["balanced", "ece"] > 0.15
    assert (
        summary.loc["balanced", "approval_rate"]
        < summary.loc["applicant_cutoff", "approval_rate"]
    )
    diffs = result.differences
    assert len(diffs) == 4
    assert (diffs["ci_low"] <= diffs["profit_difference"]).all()
    assert diffs["decisions_changed"].between(0, 1).all()


def test_cli_writes_tables(tmp_path, capsys):
    code = main(
        [
            "cost-sensitive",
            "--n",
            "3000",
            "--models",
            "logistic",
            "--n-boot",
            "20",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert "profit_difference" in capsys.readouterr().out
    for name in ("cost_sensitive.csv", "cost_sensitive_differences.csv"):
        assert (tmp_path / name).exists()
