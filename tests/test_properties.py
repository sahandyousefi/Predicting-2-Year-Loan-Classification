"""Property-based tests of invariants that hold for any valid input."""

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from hypothesis.extra import numpy as hnp  # noqa: E402

from credit_risk.data.synthetic import SyntheticSpec, make_synthetic  # noqa: E402
from credit_risk.evaluation.metrics import (  # noqa: E402
    gini,
    ks_statistic,
    lift_gain_table,
)
from credit_risk.explain.fairness_mitigation import reweighing_weights  # noqa: E402
from credit_risk.explain.reason_codes import (  # noqa: E402
    group_attributions,
    reason_codes,
)
from credit_risk.explain.reason_stability import jaccard  # noqa: E402
from credit_risk.explain.shap_explain import Attribution, explain  # noqa: E402
from credit_risk.features.engineering import FEATURE_COLUMNS, build_xy  # noqa: E402
from credit_risk.features.woe import WoEBinner  # noqa: E402
from credit_risk.models.prior_shift import adjust_to_prior  # noqa: E402
from credit_risk.models.registry import build_model  # noqa: E402
from credit_risk.monitoring.drift import psi  # noqa: E402
from credit_risk.portfolio.capital import capital_requirement  # noqa: E402

settings.register_profile("ci", max_examples=40, deadline=None)
settings.load_profile("ci")

finite = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)
probability = st.floats(1e-4, 1 - 1e-4)


@st.composite
def labeled_scores(draw, min_size=10, max_size=200):
    n = draw(st.integers(min_size, max_size))
    y = draw(hnp.arrays(np.int8, n, elements=st.integers(0, 1)))
    assume(0 < y.sum() < n)
    scores = draw(hnp.arrays(np.float64, n, elements=finite))
    return y.astype(int), scores


@lru_cache(maxsize=1)
def _fitted_logistic():
    X, y = build_xy(make_synthetic(SyntheticSpec(n=800, seed=11)))
    return build_model("logistic").fit(X, y), X


@given(labeled_scores())
def test_ks_and_gini_ranges(data):
    y, s = data
    assert 0.0 <= ks_statistic(y, s) <= 1.0
    assert -1.0 <= gini(y, s) <= 1.0


@given(labeled_scores(), st.floats(0.1, 10.0), finite)
def test_rank_metrics_invariant_to_increasing_transform(data, a, b):
    y, s = data
    t = a * s + b
    assume(np.array_equal(np.argsort(s, kind="stable"), np.argsort(t, kind="stable")))
    assume(len(np.unique(s)) == len(np.unique(t)))
    assert gini(y, t) == pytest.approx(gini(y, s), abs=1e-9)
    assert ks_statistic(y, t) == pytest.approx(ks_statistic(y, s), abs=1e-9)


@given(labeled_scores())
def test_gini_changes_sign_when_scores_are_negated(data):
    y, s = data
    assert gini(y, -s) == pytest.approx(-gini(y, s), abs=1e-9)


@given(labeled_scores(min_size=20), st.integers(2, 10))
def test_gain_table_accounts_for_every_row(data, n_bins):
    y, s = data
    table = lift_gain_table(y, s, n_bins)
    assert table["count"].sum() == len(y)
    assert table["events"].sum() == y.sum()
    assert np.all(np.diff(table["cum_gain"]) >= -1e-12)
    assert table["cum_gain"].iloc[-1] == pytest.approx(1.0)


@given(
    hnp.arrays(np.float64, st.integers(50, 300), elements=st.floats(-50, 50)),
    st.integers(0, 2**32 - 1),
)
def test_woe_bins_are_ordered_and_iv_is_non_negative(x, seed):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=len(x)) < 1 / (1 + np.exp(-x / 10))).astype(int)
    assume(0 < y.sum() < len(y))
    binner = WoEBinner(max_bins=6, min_bin_share=0.05).fit(pd.DataFrame({"x": x}), y)
    edges = binner.edges_["x"]
    assert np.all(np.diff(edges) > 0)
    table = binner.bin_table_
    assert (table["iv_contribution"] >= -1e-12).all()
    rates = table["event_rate"].to_numpy()
    assert np.all(np.diff(rates) >= -1e-12) or np.all(np.diff(rates) <= 1e-12)


@given(
    hnp.arrays(np.float64, st.integers(50, 200), elements=st.floats(-50, 50)),
    st.randoms(use_true_random=False),
)
def test_woe_transform_does_not_depend_on_row_order(x, rnd):
    y = (x > np.median(x)).astype(int)
    assume(0 < y.sum() < len(y))
    frame = pd.DataFrame({"x": x})
    binner = WoEBinner(max_bins=5).fit(frame, y)
    order = list(range(len(x)))
    rnd.shuffle(order)
    shuffled = binner.transform(frame.iloc[order])
    assert np.allclose(shuffled.loc[frame.index].to_numpy(), binner.transform(frame))


@given(st.integers(0, 2**32 - 1), st.integers(1, 30))
def test_linear_attributions_add_up_to_log_odds(seed, n):
    model, X = _fitted_logistic()
    rows = X.sample(n, random_state=seed, replace=True)
    rows = rows * np.random.default_rng(seed).uniform(0.5, 1.5, rows.shape)
    attr = explain(model, rows, background=X)
    log_odds = model.decision_function(rows)
    assert np.allclose(attr.log_odds().to_numpy(), log_odds)


@given(
    hnp.arrays(
        np.float64,
        hnp.array_shapes(min_dims=2, max_dims=2, min_side=1, max_side=20).map(
            lambda s: (s[0], len(FEATURE_COLUMNS))
        ),
        elements=st.floats(-5, 5),
    ),
    st.integers(1, 6),
)
def test_grouping_and_reason_codes(values, k):
    attr = Attribution(pd.DataFrame(values, columns=FEATURE_COLUMNS), 0.0)
    grouped = group_attributions(attr)
    assert np.allclose(grouped.sum(axis=1), attr.values.sum(axis=1))
    for row, reasons in zip(grouped.itertuples(index=False), reason_codes(attr, k)):
        contributions = [r.contribution for r in reasons]
        assert len(reasons) <= k
        assert all(c > 0 for c in contributions)
        assert contributions == sorted(contributions, reverse=True)
        assert len(reasons) == min(k, sum(round(v, 4) > 0 for v in row))


@given(
    hnp.arrays(np.float64, st.integers(20, 300), elements=st.floats(-1e3, 1e3)),
    hnp.arrays(np.float64, st.integers(20, 300), elements=st.floats(-1e3, 1e3)),
)
def test_psi_is_non_negative_and_zero_on_itself(ref, cur):
    assert psi(ref, cur) >= -1e-12
    assert psi(ref, ref) == pytest.approx(0.0, abs=1e-12)


@given(
    hnp.arrays(np.float64, st.integers(1, 100), elements=probability),
    probability,
    probability,
)
def test_prior_shift_preserves_order_and_round_trips(p, source, target):
    shifted = adjust_to_prior(p, source, target)
    order = np.argsort(p, kind="stable")
    assert np.all(np.diff(shifted[order]) >= -1e-12)
    assert np.allclose(adjust_to_prior(shifted, target, source), p, atol=1e-6)


@given(
    hnp.arrays(np.float64, st.integers(1, 50), elements=st.floats(0.0003, 0.999)),
    st.floats(0.05, 0.95),
    st.floats(0.05, 0.95),
)
def test_capital_is_non_negative_and_linear_in_lgd(p, lgd_a, lgd_b):
    k_a = capital_requirement(p, lgd_a)
    k_b = capital_requirement(p, lgd_b)
    assert (k_a >= 0).all()
    assert np.allclose(k_a * lgd_b, k_b * lgd_a)


@given(
    st.lists(st.sampled_from("ABC"), min_size=1, max_size=200),
    st.integers(0, 2**32 - 1),
)
def test_reweighing_makes_group_and_outcome_independent(groups, seed):
    # Reweighing cannot create observations, so every (group, outcome) cell
    # must be populated for independence to be reachable. Appending one row per
    # cell guarantees that; filtering with assume() rejected too many draws.
    present = sorted(set(groups))
    g = np.array(groups + present + present)
    y = np.r_[
        np.random.default_rng(seed).integers(0, 2, len(groups)),
        np.zeros(len(present), int),
        np.ones(len(present), int),
    ]
    w = reweighing_weights(g, y)
    assert np.all(w > 0)
    total = w.sum()
    for k in np.unique(g):
        for v in (0, 1):
            joint = w[(g == k) & (y == v)].sum() / total
            marginal = (w[g == k].sum() / total) * (w[y == v].sum() / total)
            assert joint == pytest.approx(marginal, abs=1e-9)


@given(st.lists(st.text(max_size=3), max_size=5), st.lists(st.text(max_size=3)))
def test_jaccard_is_symmetric_and_bounded(a, b):
    assert jaccard(a, b) == jaccard(b, a)
    assert 0.0 <= jaccard(a, b) <= 1.0
    assert jaccard(a, a) == 1.0
