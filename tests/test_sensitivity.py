import numpy as np
import pytest

from credit_risk.config import CostConfig
from credit_risk.evaluation.sensitivity import cutoff_grid, profit_at, tornado
from credit_risk.evaluation.thresholds import optimal_threshold


@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(0)
    p = np.clip(np.exp(rng.normal(-2.2, 1.0, 20000)), 1e-4, 0.99)
    return rng.binomial(1, p), p


BASE = CostConfig(lgd=0.45, ead=1.0, margin=0.08)


def test_profit_at_matches_optimal_threshold(scored):
    y, p = scored
    best = optimal_threshold(y, p, BASE)
    at = profit_at(y, p, best.threshold, BASE)
    assert at["profit_per_applicant"] == pytest.approx(best.profit_per_applicant)
    assert at["approval_rate"] == pytest.approx(best.approval_rate)


def test_grid_directions_and_regret(scored):
    y, p = scored
    grid = cutoff_grid(y, p, BASE, lgd=[0.3, 0.45, 0.6], margin=[0.05, 0.08, 0.12])
    assert len(grid) == 9
    assert (grid["regret"] >= -1e-12).all()
    base_row = grid[(grid["lgd"] == 0.45) & (grid["margin"] == 0.08)]
    assert base_row["regret"].iloc[0] == pytest.approx(0.0, abs=1e-12)
    # Higher LGD lowers the cut-off; higher margin raises it.
    by_lgd = grid[grid["margin"] == 0.08].sort_values("lgd")
    assert by_lgd["threshold"].is_monotonic_decreasing
    by_margin = grid[grid["lgd"] == 0.45].sort_values("margin")
    assert by_margin["threshold"].is_monotonic_increasing


def test_ead_scales_profit_but_not_cutoff(scored):
    y, p = scored
    grid = cutoff_grid(y, p, BASE, ead=[1.0, 2.0])
    assert grid["threshold"].nunique() == 1
    assert grid["profit"].iloc[1] == pytest.approx(2 * grid["profit"].iloc[0])
    assert grid["regret"].to_numpy() == pytest.approx([0.0, 0.0], abs=1e-12)


def test_tornado_bounds_and_order(scored):
    y, p = scored
    table = tornado(y, p, BASE, rel_change=0.3)
    assert set(table["parameter"]) == {"lgd", "margin", "ead"}
    assert table["swing"].is_monotonic_decreasing
    for side in ("low", "high"):
        assert (
            table[f"{side}_profit_reoptimized"]
            >= table[f"{side}_profit_base_cutoff"] - 1e-12
        ).all()
    lgd = table.set_index("parameter").loc["lgd"]
    assert lgd["high_profit_base_cutoff"] < 0 < lgd["low_profit_base_cutoff"]
    with pytest.raises(ValueError):
        tornado(y, p, BASE, rel_change=1.5)
