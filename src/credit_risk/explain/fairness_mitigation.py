"""Fairness mitigation for an approve-if-PD-below rule and its profit cost.

Three interventions are compared with the profit-maximizing single cut-off:

* post-processing with group-specific cut-offs (Hardt et al., 2016), either
  the smallest change that lifts every group to a floor relative to the
  most-approved group, or a common target rate for all groups;
* pre-processing by reweighing (Kamiran and Calders, 2012), which weights
  each (group, outcome) cell so that group and outcome are independent in
  the training data, and keeps a single cut-off.

Thresholds are chosen on a calibration sample and evaluated on a separate
test sample, so the reported cost includes estimation error. The profit cost
of a constraint is the fall in realized profit per applicant against the
unconstrained cut-off on the same test sample.

Group-specific cut-offs apply different standards by a protected attribute.
Under ECOA disparate treatment on age is permitted only within the narrow
terms of Regulation B, so these results quantify a trade-off for discussion;
they are not a recommendation to deploy group-specific cut-offs.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from credit_risk.config import CostConfig
from credit_risk.evaluation.thresholds import optimal_threshold


def reweighing_weights(groups, y) -> np.ndarray:
    """Weights ``P(g) P(y) / P(g, y)`` that make group and outcome independent."""
    g = pd.Series(np.asarray(groups)).astype(str)
    yy = pd.Series(np.asarray(y)).astype(int)
    n = len(g)
    p_g = g.map(g.value_counts() / n)
    p_y = yy.map(yy.value_counts() / n)
    cell = g + "|" + yy.astype(str)
    p_gy = cell.map(cell.value_counts() / n)
    return (p_g * p_y / p_gy).to_numpy(dtype=float)


def _threshold_for_rate(p: np.ndarray, rate: float) -> float:
    """Smallest cut-off ``t`` such that the share with ``p < t`` is at least
    ``rate``."""
    if rate <= 0:
        return 0.0
    s = np.sort(p)
    k = min(int(np.ceil(rate * len(s))), len(s))
    return float(np.nextafter(s[k - 1], np.inf))


def _rates(y: np.ndarray, p: np.ndarray, t: float) -> tuple[float, float]:
    approved = p < t
    goods = y == 0
    good_rate = approved[goods].mean() if goods.any() else np.nan
    return float(approved.mean()), float(good_rate)


def floor_thresholds(
    y_true,
    pd_hat,
    groups,
    base_threshold: float,
    metric: str = "approval",
    ratio: float = 0.8,
    min_group: int = 30,
) -> dict[str, float]:
    """Smallest per-group increase of the cut-off that meets a floor.

    With ``metric="approval"`` every group's approval rate must reach
    ``ratio`` times the highest group rate (the four-fifths rule). With
    ``metric="good_approval"`` the approval rate among non-defaulters must
    reach ``ratio`` times the highest, an equal opportunity floor. Groups
    already above the floor keep ``base_threshold``. With calibrated PDs,
    applicants above the break-even PD lose money in expectation, so the
    smallest change is also the cheapest.
    """
    if metric not in ("approval", "good_approval"):
        raise ValueError("metric must be 'approval' or 'good_approval'")
    y, p, g = np.asarray(y_true), np.asarray(pd_hat, dtype=float), np.asarray(groups)
    idx = 0 if metric == "approval" else 1
    labels = [k for k in pd.unique(g) if (g == k).sum() >= min_group]
    rates = {k: _rates(y[g == k], p[g == k], base_threshold)[idx] for k in labels}
    floor = ratio * max(rates.values())

    out = {}
    for k in labels:
        if rates[k] >= floor:
            out[str(k)] = base_threshold
            continue
        mask = g == k
        scores = p[mask] if metric == "approval" else p[mask & (y == 0)]
        out[str(k)] = max(base_threshold, _threshold_for_rate(scores, floor))
    return out


def parity_thresholds(
    y_true,
    pd_hat,
    groups,
    cost: CostConfig,
    metric: str = "approval",
    grid: int = 101,
    min_group: int = 30,
) -> dict[str, float]:
    """Per-group cut-offs that give every group the same rate, at the rate
    that maximizes profit.

    The common rate is searched on a grid; each group's cut-off is the
    quantile of its PDs (or of its non-defaulters' PDs for
    ``metric="good_approval"``) at that rate.
    """
    if metric not in ("approval", "good_approval"):
        raise ValueError("metric must be 'approval' or 'good_approval'")
    y, p, g = np.asarray(y_true), np.asarray(pd_hat, dtype=float), np.asarray(groups)
    labels = [k for k in pd.unique(g) if (g == k).sum() >= min_group]
    gain = np.where(y == 1, -cost.lgd, cost.margin) * cost.ead

    best: dict[str, float] = {}
    best_profit = -np.inf
    for rate in np.linspace(0, 1, grid):
        thresholds = {}
        for k in labels:
            mask = g == k
            scores = p[mask] if metric == "approval" else p[mask & (y == 0)]
            thresholds[str(k)] = _threshold_for_rate(scores, rate)
        approved = apply_thresholds(p, g, thresholds, default=1.0)
        profit = gain[approved].sum() / len(y)
        if profit > best_profit:
            best, best_profit = thresholds, profit
    return best


def apply_thresholds(
    pd_hat, groups, thresholds: Mapping[str, float], default: float
) -> np.ndarray:
    """Approval mask with each group's own cut-off; unknown groups use
    ``default``."""
    p = np.asarray(pd_hat, dtype=float)
    g = np.asarray(groups).astype(str)
    t = np.array([thresholds.get(k, default) for k in g])
    return p < t


def decision_summary(y_true, approved, groups, cost: CostConfig) -> dict[str, float]:
    """Profit and disparity of a set of approval decisions."""
    y = np.asarray(y_true)
    a = np.asarray(approved, dtype=bool)
    g = pd.Series(np.asarray(groups)).astype(str)
    gain = np.where(y == 1, -cost.lgd, cost.margin) * cost.ead
    frame = pd.DataFrame({"a": a, "g": g})
    approval = frame.groupby("g")["a"].mean()
    good_approval = frame[y == 0].groupby("g")["a"].mean()
    return {
        "profit_per_applicant": float(gain[a].sum() / len(y)),
        "approval_rate": float(a.mean()),
        "bad_rate_approved": float(y[a].mean()) if a.any() else 0.0,
        "min_disparate_impact": float(approval.min() / approval.max()),
        "max_equal_opportunity_gap": float(good_approval.max() - good_approval.min()),
    }


def mitigation_table(
    y_cal,
    p_cal,
    g_cal,
    y_test,
    p_test,
    g_test,
    cost: CostConfig,
    p_test_reweighed=None,
    p_cal_reweighed=None,
    ratio: float = 0.8,
) -> pd.DataFrame:
    """Compare mitigation strategies on a test sample.

    Cut-offs are chosen on the calibration sample. Reweighing is included
    when PDs from the reweighed model are supplied for both samples.
    """
    base_t = optimal_threshold(y_cal, p_cal, cost).threshold
    strategies: dict[str, np.ndarray] = {
        "single cut-off": np.asarray(p_test) < base_t,
        "four-fifths floor": apply_thresholds(
            p_test,
            g_test,
            floor_thresholds(y_cal, p_cal, g_cal, base_t, ratio=ratio),
            base_t,
        ),
        "equal opportunity floor": apply_thresholds(
            p_test,
            g_test,
            floor_thresholds(
                y_cal, p_cal, g_cal, base_t, metric="good_approval", ratio=0.95
            ),
            base_t,
        ),
        "demographic parity": apply_thresholds(
            p_test, g_test, parity_thresholds(y_cal, p_cal, g_cal, cost), base_t
        ),
        "equal opportunity": apply_thresholds(
            p_test,
            g_test,
            parity_thresholds(y_cal, p_cal, g_cal, cost, metric="good_approval"),
            base_t,
        ),
    }
    if p_test_reweighed is not None and p_cal_reweighed is not None:
        rw_t = optimal_threshold(y_cal, p_cal_reweighed, cost).threshold
        strategies["reweighing"] = np.asarray(p_test_reweighed) < rw_t

    rows = [
        {"strategy": name, **decision_summary(y_test, a, g_test, cost)}
        for name, a in strategies.items()
    ]
    table = pd.DataFrame(rows)
    base = table.loc[0, "profit_per_applicant"]
    table["profit_cost"] = base - table["profit_per_applicant"]
    table["profit_cost_pct"] = 100 * table["profit_cost"] / abs(base)
    return table


def mitigation_study(
    df: pd.DataFrame,
    cost: CostConfig,
    seed: int = 0,
    ratio: float = 0.8,
) -> pd.DataFrame:
    """Fit a logistic model with and without reweighing on age bands and
    compare mitigation strategies on a 40/30/30 train, calibration and test
    split."""
    from credit_risk.explain.fairness import age_band
    from credit_risk.features.engineering import build_xy
    from credit_risk.models.registry import build_model

    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    a, b = int(0.4 * n), int(0.7 * n)
    parts = shuffled.iloc[:a], shuffled.iloc[a:b], shuffled.iloc[b:]
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = (build_xy(p) for p in parts)
    g_tr, g_cal, g_te = (age_band(p["age"]).astype(str).to_numpy() for p in parts)

    plain = build_model("logistic").fit(X_tr, y_tr)
    weighted = build_model("logistic").fit(
        X_tr, y_tr, clf__sample_weight=reweighing_weights(g_tr, y_tr)
    )
    return mitigation_table(
        y_cal.to_numpy(),
        plain.predict_proba(X_cal)[:, 1],
        g_cal,
        y_te.to_numpy(),
        plain.predict_proba(X_te)[:, 1],
        g_te,
        cost,
        p_test_reweighed=weighted.predict_proba(X_te)[:, 1],
        p_cal_reweighed=weighted.predict_proba(X_cal)[:, 1],
        ratio=ratio,
    ).round(4)
