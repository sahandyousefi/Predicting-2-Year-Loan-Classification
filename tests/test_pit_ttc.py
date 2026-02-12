import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from credit_risk.data.cycle import factor_path, make_cyclical_portfolio
from credit_risk.portfolio.pit_ttc import (
    calibrate_to_rate,
    cycle_backtest,
    estimate_asset_correlation,
    implied_factor,
    to_ttc,
    vintage_default_rates,
)

RHO = 0.08


@pytest.fixture(scope="module")
def portfolio():
    return make_cyclical_portfolio(n_per_vintage=1500, n_vintages=40, rho=RHO)


def test_generator_is_reproducible_and_cyclical(portfolio):
    again = make_cyclical_portfolio(n_per_vintage=1500, n_vintages=40, rho=RHO)
    assert portfolio.equals(again)
    assert portfolio["pd_ttc"].mean() == pytest.approx(0.05, abs=1e-6)
    rates = vintage_default_rates(portfolio["dlq_2yrs"], portfolio["vintage"])
    assert len(rates) == 40
    assert rates["default_rate"].max() > 2 * rates["default_rate"].min()
    z = factor_path(4000)
    assert z.var() == pytest.approx(1.0, abs=0.1)


def test_calibrate_to_rate_is_exact_and_rank_preserving():
    p = np.random.default_rng(0).uniform(0.01, 0.5, 1000)
    q = calibrate_to_rate(p, 0.04)
    assert q.mean() == pytest.approx(0.04)
    assert np.array_equal(np.argsort(p), np.argsort(q))


def test_implied_factor_tracks_true_factor(portfolio):
    z_hat = implied_factor(
        portfolio["pd_ttc"], portfolio["dlq_2yrs"], portfolio["vintage"], RHO
    )
    z_true = portfolio.groupby("vintage")["factor"].first()
    assert np.corrcoef(z_hat, z_true)[0, 1] > 0.9


def test_asset_correlation_estimate(portfolio):
    rates = vintage_default_rates(portfolio["dlq_2yrs"], portfolio["vintage"])
    r = estimate_asset_correlation(rates["default_rate"], rates["n"])
    assert 0.03 < r < 0.2
    assert estimate_asset_correlation([0.05] * 10) == 0.0


def test_fitted_model_ttc_and_lagged_pit(portfolio):
    x = portfolio[["score"]].to_numpy()
    y = portfolio["dlq_2yrs"].to_numpy()
    pd_hat = LogisticRegression().fit(x, y).predict_proba(x)[:, 1]
    pd_ttc = to_ttc(pd_hat, y, portfolio["vintage"])
    rates = vintage_default_rates(y, portfolio["vintage"])
    assert pd_ttc.mean() == pytest.approx(rates["default_rate"].mean())
    bt = cycle_backtest(pd_ttc, y, portfolio["vintage"], RHO, lag=1)
    # A persistent cycle makes last period's factor a useful forecast.
    assert bt["error_pit"].abs().mean() < 0.7 * bt["error_ttc"].abs().mean()
    # The TTC PD is right on average over the cycle, not in each vintage.
    assert abs(bt["error_ttc"].mean()) < 0.005
