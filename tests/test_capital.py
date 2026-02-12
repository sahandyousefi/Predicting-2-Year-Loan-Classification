import numpy as np
import pytest
from scipy.stats import norm

from credit_risk.portfolio.capital import (
    asset_correlation,
    capital_requirement,
    capital_table,
    conditional_pd,
    maturity_adjustment,
    summarize_capital,
)


def test_corporate_risk_weight_matches_basel_reference():
    # BCBS illustrative risk weight for PD 1%, LGD 45%, M 2.5: 92.32%.
    k = capital_requirement([0.01], 0.45, "corporate", maturity=2.5)
    assert 12.5 * k[0] == pytest.approx(0.9232, abs=1e-4)


def test_correlation_bounds_and_maturity():
    pd = np.array([0.0003, 0.01, 0.2, 0.99])
    r = asset_correlation(pd, "other_retail")
    assert np.all((r >= 0.03) & (r <= 0.16)) and np.all(np.diff(r) < 0)
    r = asset_correlation(pd, "corporate")
    assert np.all((r >= 0.12) & (r <= 0.24))
    assert asset_correlation(pd, "mortgage") == pytest.approx(np.full(4, 0.15))
    assert np.all(maturity_adjustment(pd, 1.0) < maturity_adjustment(pd, 5.0))
    with pytest.raises(ValueError):
        asset_correlation(pd, "sovereign")


def test_conditional_pd_averages_to_pd():
    pd = np.array([0.01, 0.1])
    assert np.all(conditional_pd(pd, 0.1, 0.0) < pd)
    # Averaging the conditional PD over the factor recovers the PD.
    z = norm.ppf((np.arange(20000) + 0.5) / 20000)
    avg = conditional_pd(pd[:, None], 0.1, z[None, :]).mean(axis=1)
    assert avg == pytest.approx(pd, rel=1e-3)


def test_capital_properties():
    pd = np.array([0.0001, 0.0003, 0.01, 0.1, 1.0])
    k = capital_requirement(pd, 0.45, "other_retail")
    assert k[0] == pytest.approx(k[1])  # PD floor
    assert np.all(k[:-1] > 0) and k[-1] == 0.0
    assert capital_requirement([0.05], 0.9)[0] == pytest.approx(
        2 * capital_requirement([0.05], 0.45)[0]
    )


def test_table_and_summary():
    table = capital_table([0.01, 0.05], lgd=0.45, ead=[100.0, 50.0])
    assert table["rwa"].to_numpy() == pytest.approx(12.5 * table["capital"])
    s = summarize_capital(table)
    assert s.ead == 150.0
    assert s.expected_loss == pytest.approx(0.01 * 0.45 * 100 + 0.05 * 0.45 * 50)
    assert s.risk_weight == pytest.approx(s.rwa / 150.0)
    assert 0 < s.capital_ratio < 0.45
