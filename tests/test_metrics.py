import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from credit_risk.evaluation.metrics import (
    credit_metrics,
    gini,
    ks_statistic,
    lift_gain_table,
)


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    score = y * 1.0 + rng.normal(size=2000)
    return y, score


def test_perfect_separation():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert ks_statistic(y, s) == 1.0
    assert gini(y, s) == 1.0


def test_gini_of_a_known_ranking():
    # Three of the four bad-good pairs are ordered correctly, so AUC is 0.75.
    assert gini([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4]) == pytest.approx(0.5)


def test_ks_matches_scipy(scored):
    from scipy.stats import ks_2samp

    y, s = scored
    expected = ks_2samp(s[y == 1], s[y == 0]).statistic
    assert ks_statistic(y, s) == pytest.approx(expected, abs=1e-9)


def test_gain_reaches_one_and_lift_decreases(scored):
    y, s = scored
    table = lift_gain_table(y, s)
    assert len(table) == 10
    assert table["cum_gain"].iloc[-1] == pytest.approx(1.0)
    assert table["lift"].iloc[0] > 1 > table["lift"].iloc[-1]
    assert table["count"].sum() == len(y)


def test_gain_table_of_a_small_sample():
    table = lift_gain_table([1, 0, 1, 0, 0, 0], [6, 5, 4, 3, 2, 1], n_bins=3)
    assert table["bin"].tolist() == [1, 2, 3]
    assert table["count"].tolist() == [2, 2, 2]
    assert table["min_score"].tolist() == [5, 3, 1]
    assert table["max_score"].tolist() == [6, 4, 2]
    assert table["cum_gain"].to_numpy() == pytest.approx([0.5, 1.0, 1.0])
    assert table["lift"].to_numpy() == pytest.approx([1.5, 1.5, 0.0])
    assert table["cum_lift"].to_numpy() == pytest.approx([1.5, 1.5, 1.0])


def test_credit_metrics_are_reported_to_four_decimals(scored):
    y, s = scored
    expected = {
        "roc_auc": roc_auc_score(y, s),
        "gini": gini(y, s),
        "ks": ks_statistic(y, s),
        "pr_auc": average_precision_score(y, s),
    }
    assert credit_metrics(y, s) == {k: round(v, 4) for k, v in expected.items()}
    assert all(round(v, 4) != round(v, 5) for v in expected.values())
