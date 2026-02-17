import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.survival import DURATION, EVENT, SurvivalSpec, simulate_survival
from credit_risk.features.engineering import FEATURE_COLUMNS, add_engineered_features
from credit_risk.models.survival import DiscreteTimeHazard
from credit_risk.portfolio.term_structure import (
    PDTermStructure,
    annual_table,
    backtest_against_km,
    term_structure,
)


class ConstantHazard:
    max_time = 24

    def __init__(self, h):
        self.h = np.asarray(h, dtype=float)

    def hazard(self, X):
        return np.repeat(self.h[:, None], self.max_time, axis=1)


@pytest.fixture(scope="module")
def fitted():
    f = simulate_survival(SurvivalSpec(n=3000, seed=4)).frame
    X = add_engineered_features(f)[FEATURE_COLUMNS]
    model = DiscreteTimeHazard().fit(X, f[DURATION], f[EVENT])
    return f, X, model


def test_constant_hazard_matches_geometric_law():
    ts = term_structure(ConstantHazard([0.01, 0.02]), None, 60)
    t = np.arange(1, 61)
    for i, h in enumerate([0.01, 0.02]):
        assert ts.cumulative[i] == pytest.approx(1 - (1 - h) ** t)
        assert ts.marginal[i] == pytest.approx((1 - h) ** (t - 1) * h)
        # A constant hazard has the same forward PD in every year.
        assert ts.forward_pd(36)[i] == pytest.approx(1 - (1 - h) ** 12)
    assert ts.extrapolated_from == 24


def test_marginal_pd_sums_to_cumulative(fitted):
    _, X, model = fitted
    ts = term_structure(model, X.head(200), 48)
    assert ts.marginal.cumsum(axis=1) == pytest.approx(ts.cumulative)
    assert (np.diff(ts.cumulative, axis=1) >= 0).all()


def test_twelve_month_and_lifetime_per_account(fitted):
    _, X, model = fitted
    ts = term_structure(model, X.head(4), 60)
    term = np.array([6, 12, 36, 60])
    p12, life = ts.twelve_month(term), ts.lifetime(term)
    assert p12[0] == pytest.approx(life[0])
    assert p12[1:] == pytest.approx(model.cumulative_pd(X.head(4), 12)[1:])
    assert life[2] == pytest.approx(model.cumulative_pd(X.head(4), 36)[2])
    assert (life >= p12).all()
    assert ts.cumulative_at(0) == pytest.approx(np.zeros(4))
    with pytest.raises(ValueError):
        ts.lifetime(61)


def test_extrapolation_holds_last_hazard(fitted):
    _, X, model = fitted
    ts = term_structure(model, X.head(10), 60)
    last = model.hazard(X.head(10))[:, -1]
    assert ts.hazard[:, 36:] == pytest.approx(np.repeat(last[:, None], 24, axis=1))
    short = term_structure(model, X.head(10), 12)
    assert short.max_months == 12 and short.extrapolated_from == 12


def test_annual_table_and_weights():
    ts = PDTermStructure(np.array([[0.01] * 24, [0.05] * 24]), extrapolated_from=12)
    table = annual_table(ts)
    assert table["marginal_pd"].sum() == pytest.approx(table["cumulative_pd"].iloc[-1])
    assert table["extrapolated"].tolist() == [False, True]
    weighted = annual_table(ts, weights=[1.0, 0.0])
    assert weighted["cumulative_pd"].iloc[0] == pytest.approx(1 - 0.99**12)


def test_mean_curve_agrees_with_kaplan_meier(fitted):
    f, X, model = fitted
    table = backtest_against_km(term_structure(model, X), f[DURATION], f[EVENT])
    assert table["month"].max() == 36
    assert (table["predicted"] - table["kaplan_meier"]).abs().max() < 0.01


def test_cli_term_structure(tmp_path, capsys):
    out = tmp_path / "pd.csv"
    assert main(["term-structure", "--n", "1500", "--output", str(out)]) == 0
    assert "forward_pd" in capsys.readouterr().out
    frame = pd.read_csv(out)
    assert (frame["pd_lifetime"] >= frame["pd_12m"] - 1e-12).all()
