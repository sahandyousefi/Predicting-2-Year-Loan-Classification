import numpy as np
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.selection_stability import (
    iv_selector,
    l1_selector,
    mean_jaccard,
    nogueira_stability,
    selection_stability_study,
    stability_interval,
)
from credit_risk.features.engineering import FEATURE_COLUMNS, build_xy


@pytest.fixture(scope="module")
def df():
    return make_synthetic(SyntheticSpec(n=3000, base_rate=0.15, seed=8))


def test_identical_selections_are_fully_stable():
    Z = np.tile([1, 0, 1, 0, 0], (6, 1))
    assert nogueira_stability(Z) == pytest.approx(1.0)
    assert mean_jaccard(Z) == pytest.approx(1.0)


def test_value_on_a_small_matrix():
    Z = np.array([[1, 1, 0], [1, 0, 1]])
    assert nogueira_stability(Z) == pytest.approx(-0.5)
    assert mean_jaccard(Z) == pytest.approx(1 / 3)


def test_random_selection_has_expectation_zero():
    rng = np.random.default_rng(0)
    values = []
    for _ in range(400):
        Z = np.zeros((10, 12), dtype=int)
        for row in Z:
            row[rng.choice(12, size=4, replace=False)] = 1
        values.append(nogueira_stability(Z))
    assert np.mean(values) == pytest.approx(0.0, abs=0.02)


def test_undefined_cases_raise():
    with pytest.raises(ValueError):
        nogueira_stability(np.ones((1, 4)))
    with pytest.raises(ValueError):
        nogueira_stability(np.zeros((5, 4)))
    with pytest.raises(ValueError):
        nogueira_stability(np.ones((5, 4)))
    with pytest.raises(ValueError):
        iv_selector(threshold=0.02, top_k=3)


def test_interval_brackets_the_estimate():
    rng = np.random.default_rng(1)
    Z = (rng.random((30, 10)) < np.linspace(0.05, 0.95, 10)).astype(int)
    phi = nogueira_stability(Z)
    lo, hi = stability_interval(Z, n_boot=300, seed=2)
    assert lo < phi < hi
    assert hi - lo < 0.5


def test_selectors_on_synthetic_data(df):
    X, y = build_xy(df)
    weak = l1_selector(0.01)(X, y.to_numpy())
    strong = l1_selector(1.0)(X, y.to_numpy())
    assert weak.sum() < strong.sum()
    assert weak[FEATURE_COLUMNS.index("late_severity")]
    top = iv_selector(threshold=None, top_k=4)(X, y.to_numpy())
    assert top.sum() == 4


def test_study_tables(df):
    selectors = {
        "l1": l1_selector(0.01),
        "top 3": iv_selector(threshold=None, top_k=3),
    }
    result = selection_stability_study(df, selectors, n_boot=8, seed=3)
    summary = result.summary.set_index("selector")
    assert summary.loc["top 3", "min_selected"] == 3
    assert summary.loc["top 3", "max_selected"] == 3
    assert (summary["stability"] <= 1.0).all()
    assert (summary["ci_low"] <= summary["stability"] + 1e-12).all()
    freq = result.frequencies.set_index("feature")
    assert list(freq.index) == FEATURE_COLUMNS
    assert freq["top 3"].sum() == pytest.approx(3.0)


def test_cli_writes_tables(tmp_path, capsys):
    code = main(
        [
            "selection-stability",
            "--n",
            "2000",
            "--n-boot",
            "5",
            "--C",
            "0.01",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert "stability" in capsys.readouterr().out
    for name in ("selection_stability.csv", "selection_frequencies.csv"):
        assert (tmp_path / name).exists()
