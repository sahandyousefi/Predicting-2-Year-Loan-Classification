import numpy as np
import pytest

from credit_risk.config import CostConfig
from credit_risk.evaluation.off_policy import (
    ESTIMATORS,
    LoggedDecisions,
    approval_propensity,
    estimate_uplift,
    log_decisions,
    off_policy_study,
)

COST = CostConfig(lgd=0.45, margin=0.08)
CURRENT, PROPOSED = 0.1, 0.3


def _population(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    pd_hat = rng.uniform(0, 0.6, n)
    # True PDs are 1.5 times the stated ones, so the outcome model is wrong.
    y = (rng.uniform(size=n) < 1.5 * pd_hat).astype(float)
    return pd_hat, y


def _true_uplift(pd_hat, y):
    gain = np.where(y == 1, -COST.lgd, COST.margin)
    return (gain * ((pd_hat >= CURRENT) & (pd_hat < PROPOSED))).mean()


def test_propensity_by_region():
    e = approval_propensity([0.05, 0.1, 0.2, 0.3], 0.1, 0.25, ceiling=0.3)
    assert e.tolist() == [1.0, 0.25, 0.25, 0.0]
    with pytest.raises(ValueError, match="ceiling"):
        approval_propensity([0.1], 0.2, 0.1, ceiling=0.1)


def test_outcomes_of_declined_applicants_are_hidden():
    pd_hat, y = _population(1000)
    log = log_decisions(pd_hat, y, CURRENT, 0.2, np.random.default_rng(1))
    assert np.array_equal(np.isnan(log.default), ~log.approved)
    assert log.approved[pd_hat < CURRENT].all()


def test_full_exploration_recovers_realized_profit():
    pd_hat, y = _population(5000)
    log = log_decisions(pd_hat, y, CURRENT, 1.0, np.random.default_rng(1))
    truth = _true_uplift(pd_hat, y)
    for name in ("ips", "snips", "doubly_robust"):
        got = estimate_uplift(log, CURRENT, PROPOSED, COST, name).uplift
        assert got == pytest.approx(truth)


def test_weighted_estimators_are_unbiased_under_a_wrong_model():
    pd_hat, y = _population()
    truth = _true_uplift(pd_hat, y)
    rng = np.random.default_rng(2)
    logs = [log_decisions(pd_hat, y, CURRENT, 0.1, rng) for _ in range(200)]
    for name in ("ips", "snips", "doubly_robust"):
        draws = [estimate_uplift(x, CURRENT, PROPOSED, COST, name) for x in logs]
        values = np.array([d.uplift for d in draws])
        assert abs(values.mean() - truth) < 4 * values.std() / np.sqrt(len(values))
    direct = estimate_uplift(logs[0], CURRENT, PROPOSED, COST, "direct")
    assert direct.uplift > truth + 0.005


def test_standard_error_matches_the_spread_of_estimates():
    pd_hat, y = _population(60_000)
    rng = np.random.default_rng(3)
    for name in ("ips", "snips", "doubly_robust"):
        estimates = []
        for _ in range(400):
            idx = rng.integers(len(y), size=4000)
            log = log_decisions(pd_hat[idx], y[idx], CURRENT, 0.2, rng)
            estimates.append(estimate_uplift(log, CURRENT, PROPOSED, COST, name))
        spread = np.std([e.uplift for e in estimates])
        mean_error = np.mean([e.std_error for e in estimates])
        assert mean_error == pytest.approx(spread, rel=0.12)


def test_tighter_cutoff_needs_no_random_approvals():
    pd_hat, y = _population(5000)
    log = log_decisions(pd_hat, y, PROPOSED, 0.0, np.random.default_rng(1))
    estimate = estimate_uplift(log, PROPOSED, CURRENT, COST, "ips")
    assert estimate.uplift == pytest.approx(-_true_uplift(pd_hat, y))


def test_region_without_approvals_is_refused():
    pd_hat, y = _population(1000)
    log = log_decisions(pd_hat, y, CURRENT, 0.1, np.random.default_rng(1), ceiling=0.2)
    estimate_uplift(log, CURRENT, 0.2, COST)
    estimate_uplift(log, CURRENT, PROPOSED, COST, "direct")
    with pytest.raises(ValueError, match="never approved"):
        estimate_uplift(log, CURRENT, PROPOSED, COST)


def test_identical_cutoffs_have_zero_uplift():
    pd_hat, y = _population(1000)
    log = log_decisions(pd_hat, y, CURRENT, 0.1, np.random.default_rng(1))
    assert estimate_uplift(log, CURRENT, CURRENT, COST).uplift == 0


def test_invalid_logs_are_rejected():
    one = np.ones(2)
    with pytest.raises(ValueError, match="same non-zero length"):
        LoggedDecisions(one, one, one.astype(bool), np.ones(3))
    with pytest.raises(ValueError, match="propensity zero"):
        LoggedDecisions(one, np.zeros(2), one.astype(bool), one)


def test_study_compares_estimators_with_the_known_profit():
    study = off_policy_study(
        COST, explore=(0.0, 0.5), n_log=4000, n_population=20_000, repeats=40
    )
    t = study.table
    assert t.loc[t["explore"] == 0, "estimator"].tolist() == ["direct"]
    assert t.loc[t["explore"] == 0.5, "estimator"].tolist() == list(ESTIMATORS)
    assert study.default_rate_between > study.mean_pd_between
    weighted = t[(t["explore"] == 0.5) & (t["estimator"] != "direct")]
    direct = t[t["estimator"] == "direct"]
    assert weighted["bias"].abs().max() < direct["bias"].abs().min()
    assert (weighted["coverage"] > 0.8).all()
