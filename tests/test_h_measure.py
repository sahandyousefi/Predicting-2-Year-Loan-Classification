import numpy as np
import pytest
from scipy.stats import beta

from credit_risk.evaluation.emp import EMPParams
from credit_risk.evaluation.h_measure import (
    CostDistribution,
    crossing_scores,
    h_measure,
    h_table,
    lending_costs,
    prior_costs,
)


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.3, size=1500)
    return y, np.round(1.2 * y + rng.normal(size=y.size), 1)


@pytest.mark.parametrize(
    ("costs", "expected"),
    [
        (CostDistribution(2, 2), 0.1575659189),
        (CostDistribution(2, 5), 0.0414050617),
        (CostDistribution(2, 10 / 7), 0.1888959634),
    ],
)
def test_agrees_with_the_hmeasure_package(costs, expected):
    # Reference values from hmeasure 0.1.6, whose severity ratio r corresponds
    # to Beta(2, 1 + 1 / r); r = 1, 0.25 and 7 / 3 here.
    y = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 0])
    score = [0.849, 0.103, 0.438, 0.46, 0.909, 0.792, 0.53, 0.138, 0.732, 0.23]
    assert h_measure(y, score, costs) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("prior", [None, 0.05])
def test_closed_form_matches_a_search_over_all_cutoffs(sample, prior):
    y, s = sample
    costs = CostDistribution(2.1, 9.7)
    pi1 = y.mean() if prior is None else prior
    c = beta.ppf((np.arange(4000) + 0.5) / 4000, costs.a, costs.b)[:, None]
    cutoffs = np.r_[np.unique(s), np.inf]
    r1 = np.array([(s[y == 1] >= t).mean() for t in cutoffs])
    r0 = np.array([(s[y == 0] >= t).mean() for t in cutoffs])
    loss = (c * (1 - pi1) * r0 + (1 - c) * pi1 * (1 - r1)).min(axis=1)
    trivial = np.minimum(c * (1 - pi1), (1 - c) * pi1)
    assert h_measure(y, s, costs, prior) == pytest.approx(
        1 - loss.mean() / trivial.mean(), abs=1e-4
    )


def test_range_and_invariance(sample):
    y, s = sample
    assert h_measure(y, y) == pytest.approx(1)
    assert h_measure(y, np.zeros(len(y))) == pytest.approx(0)
    assert h_measure(y, np.exp(s)) == pytest.approx(h_measure(y, s))


def test_prior_costs_have_their_mode_at_the_default_rate():
    costs = prior_costs(0.2)
    assert (costs.a - 1) / (costs.a + costs.b - 2) == pytest.approx(0.2)


def test_lending_costs_centre_on_the_break_even_pd():
    tight = lending_costs(0.45, 0.08, lgd_std=0.01, margin_std=0.001)
    assert tight.mean == pytest.approx(0.08 / 0.53, abs=1e-3)
    wide = lending_costs(0.45, 0.08, lgd_std=0.2, margin_std=0.03)
    rng = np.random.default_rng(0)
    k_loss, k_gain = 0.45 * 0.55 / 0.2**2 - 1, 0.08 * 0.92 / 0.03**2 - 1
    loss = rng.beta(0.45 * k_loss, 0.55 * k_loss, 200_000)
    gain = rng.beta(0.08 * k_gain, 0.92 * k_gain, 200_000)
    c = gain / (gain + loss)
    assert wide.mean == pytest.approx(c.mean(), abs=2e-3)
    assert wide.std == pytest.approx(c.std(), abs=3e-3)


def test_lending_costs_allow_one_fixed_input():
    assert lending_costs(0.45, 0.08, lgd_std=0.2, margin_std=0).std > 0
    with pytest.raises(ValueError, match="both be zero"):
        lending_costs(0.45, 0.08, lgd_std=0, margin_std=0)
    with pytest.raises(ValueError, match="std"):
        lending_costs(0.45, 0.08, lgd_std=0.6, margin_std=0)


def test_equal_auc_does_not_imply_equal_h():
    y, scores = crossing_scores(n=40_000)
    costs = lending_costs(0.45, 0.08, 0.2, 0.03)
    table = h_table(scores, y, costs, emp_params=EMPParams(roi=0.08), n_boot=10)
    table = table.set_index("model")
    assert table["roc_auc"].to_numpy() == pytest.approx(0.78, abs=0.01)
    assert table["rank_h"].to_dict() == {
        "spread 1.6": 1,
        "spread 0.6": 2,
        "spread 1": 3,
    }
    assert table.loc["spread 1.6", "h"] - table.loc["spread 1", "h"] > 0.03
    assert table.loc["spread 1.6", "h_diff_vs_best"] == 0
    assert (table["diff_ci_low"] <= table["diff_ci_high"]).all()


def test_invalid_inputs():
    with pytest.raises(ValueError, match="positive"):
        CostDistribution(0, 1)
    with pytest.raises(ValueError, match="default prior"):
        h_measure([0, 0], [0.1, 0.2])
    with pytest.raises(ValueError, match="auc"):
        crossing_scores(auc=0.5)
