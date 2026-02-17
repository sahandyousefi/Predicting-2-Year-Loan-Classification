import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from credit_risk.cli import main
from credit_risk.config import CostConfig
from credit_risk.evaluation.calibration_selection import (
    BetaCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    cross_validate_calibrators,
    decision_effect,
    select_calibrator,
)


def _sample(n, seed, distort, mu=-1.7, sd=1.0):
    rng = np.random.default_rng(seed)
    true = expit(rng.normal(mu, sd, n))
    y = (rng.uniform(size=n) < true).astype(int)
    return distort(true), y, true


def test_beta_is_close_to_identity_on_calibrated_scores():
    p, y, _ = _sample(20000, 0, lambda t: t)
    cal = BetaCalibrator().fit(p, y)
    assert cal.a_ == pytest.approx(1.0, abs=0.1)
    assert cal.b_ == pytest.approx(1.0, abs=0.25)
    assert cal.c_ == pytest.approx(0.0, abs=0.25)


def test_platt_recovers_a_log_odds_shift():
    p, y, true = _sample(20000, 1, lambda t: expit(logit(t) + 1.5))
    q = PlattCalibrator().fit(p, y).predict(p)
    assert np.abs(q - true).max() < 0.03


def test_beta_fixes_one_sided_distortion_that_platt_cannot():
    def distort(t):
        # Inverse of a beta map with a = 2 and b = 0.5, solved on a grid.
        grid = np.linspace(1e-4, 1 - 1e-4, 20001)
        mapped = expit(2 * np.log(grid) - 0.5 * np.log(1 - grid) + 1.0)
        return np.interp(t, mapped, grid)

    p, y, _ = _sample(20000, 2, distort, mu=0.0, sd=2.0)
    cv = cross_validate_calibrators(p, y, methods=("platt", "beta")).set_index("method")
    assert cv.loc["beta", "log_loss"] < cv.loc["platt", "log_loss"] - 0.005
    assert cv.loc["beta", "ece"] < cv.loc["platt", "ece"]
    cal = BetaCalibrator().fit(p, y)
    assert cal.a_ == pytest.approx(2.0, abs=0.3)


def test_beta_coefficients_are_non_negative():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.01, 0.99, 3000)
    for y in (rng.integers(0, 2, 3000), (p < 0.5).astype(int)):
        cal = BetaCalibrator().fit(p, y)
        assert cal.a_ >= 0 and cal.b_ >= 0
        assert np.isfinite(cal.predict(p)).all()


def test_isotonic_is_monotone_and_bounded():
    p, y, _ = _sample(2000, 4, lambda t: t**0.5)
    order = np.argsort(p)
    q = IsotonicCalibrator().fit(p, y).predict(p[order])
    assert (np.diff(q) >= 0).all()
    assert ((q > 0) & (q < 1)).all()


def test_selection_and_decisions_on_inflated_scores():
    p, y, _ = _sample(16000, 5, lambda t: expit(logit(t) + 2.0))
    cal, test = slice(0, 8000), slice(8000, None)
    cv = cross_validate_calibrators(p[cal], y[cal])
    assert select_calibrator(cv) != "none"
    assert cv["log_loss"].is_monotonic_increasing
    effect = decision_effect(p[cal], y[cal], p[test], y[test], CostConfig())
    effect = effect.set_index("method")
    assert effect.attrs["cutoff"] == pytest.approx(0.08 / 0.53)
    assert (
        effect.loc["none", "approval_rate"] < 0.5 * effect.loc["platt", "approval_rate"]
    )
    assert (
        effect.loc["platt", "profit_per_applicant"]
        > effect.loc["none", "profit_per_applicant"]
    )
    assert effect.loc["platt", "mean_pd"] == pytest.approx(y[test].mean(), abs=0.02)


def test_cli_calibration_select(tmp_path, capsys):
    out = tmp_path / "cal.csv"
    assert main(["calibration-select", "--n", "3000", "--output", str(out)]) == 0
    assert "Selected by cross-validated log loss" in capsys.readouterr().out
    assert set(pd.read_csv(out)["method"]) == {"none", "platt", "isotonic", "beta"}
