import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.schema import TARGET
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.explain.interactions import h_statistic, interaction_study


@pytest.fixture(scope="module")
def grid():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"])


def test_additive_function_has_no_interaction(grid):
    table = h_statistic(lambda X: np.sin(X["a"]) + X["b"] ** 2 + X["c"], grid)
    assert np.allclose(table["h2"], 0, atol=1e-12)
    assert np.allclose(table["h_abs"], 0, atol=1e-12)


def test_pure_product_is_all_interaction(grid):
    # For a product of centred inputs both main effects vanish on average.
    centred = grid - grid.mean()
    table = h_statistic(lambda X: X["a"] * X["b"], centred, ["a", "b"], 300)
    assert table["h2"].iloc[0] == pytest.approx(1.0, abs=0.02)


def test_mixed_function_orders_pairs(grid):
    table = h_statistic(lambda X: X["a"] + X["b"] + 2 * X["a"] * X["c"], grid)
    pairs = table.set_index(["feature_a", "feature_b"])["h2"]
    assert pairs[("a", "b")] == pytest.approx(0, abs=1e-12)
    assert pairs[("a", "c")] > 0.3
    assert pairs[("b", "c")] == pytest.approx(0, abs=1e-12)


def test_planted_interaction_is_flagged():
    df = make_synthetic(SyntheticSpec(n=4000, base_rate=0.2, seed=5, interaction=3))
    table = interaction_study(
        df.drop(columns=[TARGET]),
        df[TARGET],
        features=["age", "rev_util", "monthly_inc", "late_90"],
        n_points=50,
        n_null=6,
    )
    top = table.iloc[0]
    assert {top["feature_a"], top["feature_b"]} == {"age", "rev_util"}
    assert top["flagged"] and top["z"] > 5
    assert table["flagged"].sum() == 1


def test_interaction_term_off_leaves_generator_unchanged():
    a = make_synthetic(SyntheticSpec(n=500, seed=2))
    b = make_synthetic(SyntheticSpec(n=500, seed=2, interaction=0.0))
    pd.testing.assert_frame_equal(a, b)


def test_cli(tmp_path, capsys):
    args = ["interactions", "--n", "1500", "--n-points", "30", "--n-null", "3"]
    assert main([*args, "--output-dir", str(tmp_path)]) == 0
    assert (tmp_path / "interactions.csv").exists()
    assert "flagged" in capsys.readouterr().out
