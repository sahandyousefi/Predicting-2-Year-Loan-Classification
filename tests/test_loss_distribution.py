import numpy as np
import pytest

from credit_risk.portfolio.loss_distribution import (
    granular_quantile,
    quantile_interval,
    risk_measures,
    simulate_losses,
)


def test_expected_loss_matches_analytic_value():
    rng = np.random.default_rng(0)
    pd = rng.uniform(0.005, 0.1, 300)
    ead = rng.uniform(1, 5, 300)
    losses = simulate_losses(pd, 0.45, ead, n_sims=6000, seed=1)
    el = float(np.sum(pd * 0.45 * ead))
    se = losses.std() / np.sqrt(len(losses))
    assert abs(losses.mean() - el) < 4 * se


def test_large_portfolio_converges_to_granular_quantile():
    pd = np.full(4000, 0.03)
    losses = simulate_losses(pd, 1.0, 1.0 / 4000, rho=0.12, n_sims=20000, seed=2)
    m = risk_measures(losses, levels=(0.99,))
    exact = granular_quantile(pd, 1.0, 1.0 / 4000, rho=0.12, q=0.99)
    assert m.var[0.99] == pytest.approx(exact, rel=0.05)


def test_concentration_raises_tail_risk():
    pd = np.full(20, 0.03)
    losses = simulate_losses(pd, 1.0, 1.0 / 20, rho=0.12, n_sims=20000, seed=3)
    exact = granular_quantile(pd, 1.0, 1.0 / 20, rho=0.12, q=0.99)
    assert risk_measures(losses, (0.99,)).var[0.99] > exact


def test_risk_measures_ordering_and_interval():
    losses = simulate_losses(np.full(200, 0.05), n_sims=5000, seed=4)
    m = risk_measures(losses)
    assert m.expected_loss < m.var[0.99] <= m.var[0.999]
    assert m.es[0.99] >= m.var[0.99] and m.es[0.999] >= m.var[0.999]
    assert m.unexpected_loss(0.99) == pytest.approx(m.var[0.99] - m.expected_loss)
    lo, hi = quantile_interval(losses, 0.99)
    assert lo <= m.var[0.99] <= hi


def test_factor_shift_and_independence():
    pd = np.full(500, 0.02)
    base = simulate_losses(pd, n_sims=3000, seed=5)
    stressed = simulate_losses(pd, n_sims=3000, seed=5, z_shift=-1.0)
    assert stressed.mean() > 1.5 * base.mean()
    # Zero correlation gives a binomial number of defaults.
    indep = simulate_losses(pd, 1.0, 1.0, rho=0.0, n_sims=4000, seed=6)
    assert indep.var() == pytest.approx(500 * 0.02 * 0.98, rel=0.1)
    with pytest.raises(ValueError):
        simulate_losses(pd, lgd=-0.1, n_sims=10)
