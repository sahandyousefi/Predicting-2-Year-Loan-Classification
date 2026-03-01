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


@pytest.mark.parametrize(
    ("pd", "asset_class", "risk_weight"),
    [
        (0.0003, "corporate", 0.1444),
        (0.01, "corporate", 0.9232),
        (0.01, "mortgage", 0.5640),
        (0.0003, "other_retail", 0.0445),
        (0.01, "other_retail", 0.4577),
        (0.01, "revolving", 0.1722),
    ],
)
def test_risk_weights_match_the_basel_reference_table(pd, asset_class, risk_weight):
    # Illustrative risk weights of BCBS (2006), Annex 5, for LGD 45% and a
    # maturity of 2.5 years, which are also the defaults.
    assert 12.5 * capital_requirement([pd], asset_class=asset_class)[0] == (
        pytest.approx(risk_weight, abs=5e-5)
    )
    table = capital_table([pd], asset_class=asset_class)
    assert table["rwa"][0] == pytest.approx(risk_weight, abs=5e-5)


def test_retail_correlation_falls_from_16_to_3_percent():
    assert asset_correlation([0.0, 1.0]) == pytest.approx([0.16, 0.03])


def test_maturity_adjustment_is_one_at_one_year():
    pd = np.array([0.001, 0.05])
    assert maturity_adjustment(pd, 1.0) == pytest.approx([1.0, 1.0])
    assert maturity_adjustment(pd) == pytest.approx(maturity_adjustment(pd, 2.5))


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
    assert k[0] == k[1] == capital_requirement([0.0003], pd_floor=0.0)[0]
    assert np.all(k[:-1] > 0) and k[-1] == 0.0
    assert capital_requirement([0.05], 0.9)[0] == pytest.approx(
        2 * capital_requirement([0.05], 0.45)[0]
    )


def test_pds_above_one_are_treated_as_defaulted():
    assert capital_requirement([1.2], asset_class="corporate")[0] == 0.0
    assert capital_table([1.2])["pd"][0] == 1.0


def test_table_and_summary():
    table = capital_table([0.01, 0.05], lgd=0.45, ead=[100.0, 50.0])
    assert table["rwa"].to_numpy() == pytest.approx(12.5 * table["capital"])
    s = summarize_capital(table)
    assert s.ead == 150.0
    assert s.expected_loss == pytest.approx(0.01 * 0.45 * 100 + 0.05 * 0.45 * 50)
    assert s.risk_weight == pytest.approx(s.rwa / 150.0)
    assert 0 < s.capital_ratio < 0.45
