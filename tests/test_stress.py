import numpy as np
import pytest

from credit_risk.portfolio.capital import conditional_pd
from credit_risk.portfolio.loss_distribution import simulate_losses
from credit_risk.portfolio.master_scale import geometric_scale
from credit_risk.portfolio.stress import (
    Scenario,
    grade_migration,
    run_stress,
    shift_for_default_rate,
    stressed_pd,
)


def _portfolio(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(np.exp(rng.normal(-3.8, 1.0, n)), 1e-4, 0.9)


def test_zero_shift_is_identity_and_adverse_raises_pd():
    pd = _portfolio()
    assert stressed_pd(pd, 0.0) == pytest.approx(pd)
    assert np.all(stressed_pd(pd, -1.0) > pd)
    assert np.all(stressed_pd(pd, 1.0) < pd)


def test_stressed_pd_equals_factor_average():
    pd, rho, mu = np.array([0.02]), 0.1, -1.5
    z = mu + np.random.default_rng(1).standard_normal(400_000)
    mc = conditional_pd(pd, rho, z).mean()
    assert stressed_pd(pd, mu, rho)[0] == pytest.approx(mc, rel=0.01)


def test_shift_hits_target_default_rate():
    pd = _portfolio()
    mu = shift_for_default_rate(pd, 0.06)
    assert mu < 0
    assert stressed_pd(pd, mu).mean() == pytest.approx(0.06, abs=1e-8)


def test_stress_table_is_monotonic_across_scenarios():
    pd = _portfolio()
    table = run_stress(pd, lgd=0.45, ead=1.0)
    assert list(table["scenario"]) == ["baseline", "adverse", "severely_adverse"]
    for col in ("default_rate", "expected_loss", "capital"):
        assert table[col].is_monotonic_increasing
    assert table["default_rate_change"].iloc[0] == 0
    assert table["default_rate"].iloc[0] == pytest.approx(pd.mean())


def test_stressed_mean_loss_matches_shifted_simulation():
    pd = _portfolio(400, seed=2)
    table = run_stress(pd, scenarios=[Scenario("s", -1.0, 1.0)])
    losses = simulate_losses(pd, n_sims=8000, seed=3, z_shift=-1.0)
    assert losses.mean() == pytest.approx(table["expected_loss"].iloc[0], rel=0.05)


def test_grade_migration_rows_sum_to_one_and_move_down():
    scale = geometric_scale(6, 0.002, 0.3)
    pd = _portfolio()
    mig = grade_migration(pd, stressed_pd(pd, -1.5), scale)
    assert mig.shape == (6, 6)
    populated = mig.sum(axis=1) > 0
    assert mig[populated].sum(axis=1).to_numpy() == pytest.approx(1.0)
    # No account improves its grade under an adverse shift.
    assert np.allclose(np.tril(mig.to_numpy(), -1), 0.0)
    with pytest.raises(ValueError):
        Scenario("bad", 0.0, 0.0)
