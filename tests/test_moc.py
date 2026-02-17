import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from credit_risk.cli import main
from credit_risk.portfolio.moc import (
    MarginOfConservatism,
    calibration_capital_effect,
    effective_years,
    lag1_autocorrelation,
    long_run_default_rate,
    simulate_default_rates,
    window_study,
)


def test_lag1_autocorrelation_and_effective_years():
    alternating = np.array([0.01, 0.03] * 10)
    assert lag1_autocorrelation(alternating) == pytest.approx(-0.95)
    # Negative autocorrelation never shrinks the interval.
    assert effective_years(alternating) == pytest.approx(20)
    smooth = np.sin(np.linspace(0, np.pi, 20))
    assert effective_years(smooth) < 5
    assert lag1_autocorrelation(np.full(5, 0.02)) == 0.0


def test_long_run_estimate_hand_computed():
    dr = np.array([0.02, 0.04, 0.03, 0.05, 0.01])
    est = long_run_default_rate(dr, confidence=0.9, adjust_autocorrelation=False)
    se = dr.std(ddof=1) / np.sqrt(5)
    assert est.arithmetic == pytest.approx(0.03)
    assert est.upper == pytest.approx(0.03 + t.ppf(0.9, 4) * se)
    assert est.moc_c == pytest.approx(est.upper - est.arithmetic)
    assert est.pooled is None


def test_pooled_rate_weights_by_volume():
    est = long_run_default_rate([0.01, 0.01, 0.05], obligors=[100, 100, 800])
    assert est.arithmetic == pytest.approx(0.07 / 3)
    assert est.pooled == pytest.approx((1 + 1 + 40) / 1000)


def test_autocorrelation_widens_the_bound():
    dr = simulate_default_rates(30, seed=2)["default_rate"]
    adjusted = long_run_default_rate(dr)
    naive = long_run_default_rate(dr, adjust_autocorrelation=False)
    assert adjusted.effective_years < naive.effective_years
    assert adjusted.upper > naive.upper


def test_invalid_inputs():
    with pytest.raises(ValueError):
        long_run_default_rate([0.01, 0.02])
    with pytest.raises(ValueError):
        long_run_default_rate([0.01, 0.02, 0.03], confidence=1.0)


def test_simulated_rates_and_growth():
    d = simulate_default_rates(400, obligors=2000, growth=0.0, seed=1)
    assert d["default_rate"].mean() == pytest.approx(
        d["expected_rate"].mean(), abs=1e-3
    )
    assert lag1_autocorrelation(d["default_rate"]) > 0.3
    grown = simulate_default_rates(5, obligors=1000, growth=0.1)
    assert grown["obligors"].tolist() == [1000, 1100, 1210, 1331, 1464]


def test_window_study_coverage():
    d = simulate_default_rates(300, seed=3)
    study = window_study(d["default_rate"], d["expected_rate"].mean(), (5, 20))
    assert (study["coverage_adjusted"] >= study["coverage_naive"]).all()
    assert study["sd"].is_monotonic_decreasing
    assert study["bias"].abs().max() < 0.002


def test_margin_total_and_capital_effect():
    moc = MarginOfConservatism(a=0.002, b=0.001, c=0.004)
    assert moc.total == pytest.approx(0.007)
    rng = np.random.default_rng(0)
    pd_model = 1 / (1 + np.exp(-rng.normal(-1, 1, 2000)))
    table = calibration_capital_effect(
        pd_model, {"best": 0.03, "with margin": 0.03 + moc.total}
    )
    assert table["mean_pd"].tolist() == pytest.approx([0.03, 0.037])
    assert table["capital_change"].iloc[0] == 0.0
    assert table["capital_change"].iloc[1] > 0


def test_cli_moc(tmp_path, capsys):
    out = tmp_path / "moc.csv"
    code = main(
        [
            "moc",
            "--n",
            "1500",
            "--study-years",
            "60",
            "--moc-a",
            "0.002",
            "--output",
            str(out),
        ]
    )
    assert code == 0
    assert "MoC C" in capsys.readouterr().out
    table = pd.read_csv(out).set_index("calibration")
    assert table.loc["Long-run average plus MoC", "capital_change"] > 0
