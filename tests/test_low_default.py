import numpy as np
import pytest
from scipy.stats import binom

from credit_risk.portfolio.capital import capital_requirement, conditional_pd
from credit_risk.portfolio.low_default import (
    coverage_study,
    few_defaults_probability,
    low_default_table,
    prudent_pds,
    scale_to_rate,
    upper_pd,
)

# Grades A, B and C of the example in Pluto and Tasche (2006).
ACCOUNTS = [100, 400, 300]


@pytest.mark.parametrize("confidence", [0.5, 0.9, 0.99])
def test_zero_defaults_have_a_closed_form(confidence):
    pools = np.array([800, 700, 300])
    expected = 1 - (1 - confidence) ** (1 / pools)
    assert prudent_pds(ACCOUNTS, [0, 0, 0], confidence) == pytest.approx(expected)


def test_bound_solves_its_definition():
    for rho in (0.0, 0.12):
        bound = upper_pd(800, 3, 0.9, rho)
        assert few_defaults_probability(bound, 800, 3, rho) == pytest.approx(0.1)


def test_factor_integral_matches_simulation():
    rng = np.random.default_rng(0)
    p = conditional_pd(0.01, 0.12, rng.normal(size=200_000))
    simulated = binom.cdf(3, 800, p).mean()
    assert few_defaults_probability(0.01, 800, 3, 0.12) == pytest.approx(
        simulated, abs=0.003
    )


def test_bounds_rise_with_confidence_correlation_and_defaults():
    base = upper_pd(800, 2, 0.9, 0.12)
    assert upper_pd(800, 2, 0.95, 0.12) > base
    assert upper_pd(800, 2, 0.9, 0.2) > base
    assert upper_pd(800, 3, 0.9, 0.12) > base
    assert upper_pd(1600, 2, 0.9, 0.12) < base
    assert upper_pd(800, 2, 0.9, 1e-6) == pytest.approx(upper_pd(800, 2), rel=1e-3)


def test_bounds_keep_the_order_of_the_grades():
    # The first grade defaults more often than the pool of the worse grades.
    bounds = prudent_pds([100, 5000], [8, 0], 0.9)
    assert bounds[0] == bounds[1] == pytest.approx(upper_pd(5100, 8))


def test_every_account_defaulting_gives_a_bound_of_one():
    assert upper_pd(5, 5, 0.9, 0.12) == 1.0


def test_scaling_hits_the_target_and_keeps_ratios():
    pds = np.array([0.01, 0.02, 0.04])
    scaled = scale_to_rate(pds, ACCOUNTS, 0.005)
    assert np.average(scaled, weights=ACCOUNTS) == pytest.approx(0.005)
    assert scaled / scaled[0] == pytest.approx(pds / pds[0])


def test_table_orders_the_estimates():
    table = low_default_table(ACCOUNTS, [0, 2, 1], labels=["A", "B", "C"])
    assert list(table["grade"]) == ["A", "B", "C"]
    assert (table["pd_observed"] < table["pd_independent"]).all()
    assert (table["pd_independent"] < table["pd_correlated"]).all()
    assert (table["pd_scaled"] < table["pd_correlated"]).all()
    # A grade without defaults still carries the capital of the PD floor.
    assert table["k_observed"][0] == pytest.approx(float(capital_requirement(0.0003)))


def test_coverage_needs_the_right_correlation():
    table = coverage_study(
        [1000, 600, 300], [0.002, 0.005, 0.02], n_sim=1500, seed=1
    ).set_index(["rho_true", "rho_assumed"])
    assert table.loc[(0.0, 0.0), "all_grades"] > 0.88
    assert table.loc[(0.12, 0.12), "all_grades"] > 0.88
    assert table.loc[(0.12, 0.0), "all_grades"] < 0.75


@pytest.mark.parametrize(
    "call",
    [
        lambda: prudent_pds([10, 0], [0, 0]),
        lambda: prudent_pds([10], [11]),
        lambda: prudent_pds([10, 10], [0]),
        lambda: upper_pd(10, 0, 1.0),
        lambda: upper_pd(10, 0, 0.9, 1.0),
        lambda: scale_to_rate([0.1], [10], 0),
        lambda: coverage_study([10, 10], [0.2, 0.1]),
    ],
)
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()
