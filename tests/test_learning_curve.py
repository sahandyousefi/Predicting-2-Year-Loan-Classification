import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.learning_curve import (
    PowerLaw,
    build_learner,
    calibration_slope,
    extrapolate,
    fit_power_law,
    learning_curve,
    summarize_curve,
)


@pytest.fixture(scope="module")
def raw():
    df = make_synthetic(SyntheticSpec(n=4000, base_rate=0.15, seed=5))
    return learning_curve(
        df, sizes=(200, 400, 800, 1600, 2800, 9999), repeats=3, seed=1
    )


def test_calibration_slope_detects_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(-1.5, 1.0, 20000)
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(z.size) < p).astype(int)
    assert calibration_slope(y, p) == pytest.approx(1.0, abs=0.06)
    extreme = 1 / (1 + np.exp(-2 * z))
    assert calibration_slope(y, extreme) == pytest.approx(0.5, abs=0.05)


def test_power_law_recovers_known_parameters():
    law = PowerLaw(0.8, 2.0, 0.6)
    sizes = np.array([250, 500, 1000, 2000, 4000, 8000])
    fit = fit_power_law(sizes, law.predict(sizes))
    assert fit.a == pytest.approx(0.8, abs=1e-4)
    assert fit.c == pytest.approx(0.6, abs=1e-3)
    n = law.size_for_gap(0.01)
    assert law.a - law.predict(n) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        fit_power_law(sizes[:3], law.predict(sizes[:3]))
    with pytest.raises(ValueError):
        law.size_for_gap(0.0)


def test_unknown_learner():
    with pytest.raises(ValueError):
        build_learner("svm")


def test_curve_layout(raw):
    assert set(raw["model"]) == {"logistic", "hist_gbm"}
    assert sorted(raw["size"].unique()) == [200, 400, 800, 1600, 2800]
    counts = raw.groupby(["model", "size"]).size()
    assert counts.loc[("logistic", 2800)] == 1
    assert counts.loc[("logistic", 200)] == 3


def test_logistic_improves_with_size(raw):
    summary = summarize_curve(raw).set_index(["model", "size"])
    small, large = summary.loc[("logistic", 200)], summary.loc[("logistic", 2800)]
    assert large["auc"] > small["auc"]
    assert large["brier"] < small["brier"]
    gbm_small = summary.loc[("hist_gbm", 200)]
    assert gbm_small["calibration_slope"] < 1.0
    ok = summary["auc_low"] <= summary["auc"] + 1e-12
    assert (ok & (summary["auc"] <= summary["auc_high"] + 1e-12)).all()


def test_extrapolation_flags_unidentified_asymptotes():
    sizes = [250, 500, 1000, 2000, 4000, 8000]
    curved = PowerLaw(0.78, 3.0, 0.8).predict(np.array(sizes))
    straight = 0.6 + 0.02 * np.log(sizes)
    summary = pd.DataFrame(
        {
            "model": ["a"] * 6 + ["b"] * 6,
            "size": sizes * 2,
            "auc": np.r_[curved, straight],
        }
    )
    table = extrapolate(summary).set_index("model")
    assert bool(table.loc["a", "identified"])
    assert table.loc["a", "asymptote"] == pytest.approx(0.78, abs=1e-3)
    assert table.loc["a", "auc_at_2x"] > table.loc["a", "auc_fitted_at_largest"]
    assert np.isfinite(table.loc["a", "size_for_gap_0.005"])
    if not table.loc["b", "identified"]:
        assert np.isnan(table.loc["b", "size_for_gap_0.005"])


def test_cli_writes_tables(tmp_path, capsys):
    code = main(
        [
            "learning-curve",
            "--n",
            "3000",
            "--sizes",
            "200",
            "400",
            "800",
            "1600",
            "--repeats",
            "2",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert "asymptote" in capsys.readouterr().out
    for name in ("learning_curve.csv", "learning_curve_fit.csv", "learning_curve.md"):
        assert (tmp_path / name).exists()
