"""Approval disparity when the protected attribute is not recorded.

Regulation B bars most lenders from collecting race or ethnicity on credit
applications, so disparities are estimated from a proxy: the probability
:math:`q(z) = P(A = 1 \\mid Z = z)` of belonging to the protected group given
surname and address (Elliott et al., 2009; CFPB, 2014). With approval
:math:`D`, group share :math:`\\pi = P(A = 1)` and the joint share
:math:`J = P(D = 1, A = 1)`, the disparity is

.. math::

    \\delta = P(D = 1 \\mid A = 1) - P(D = 1 \\mid A = 0)
        = \\frac{J - \\pi\\,P(D = 1)}{\\pi (1 - \\pi)},

and :math:`J` depends on how :math:`A` and :math:`D` are related at equal
:math:`z`, which data without :math:`A` cannot show. The module computes

* the threshold and the weighted estimate, the two estimators in common use.
  The second is off by :math:`-E[\\mathrm{Cov}(A, D \\mid Z)] /
  \\{\\pi(1 - \\pi)\\}` (Chen et al., 2019);
* bounds that hold for every relation consistent with the observed approval
  rates and proxy values (Kallus et al., 2022);
* narrower bounds under a stated limit on the approval gap between the groups
  at equal :math:`z`, and the gap at which the sign of the disparity is lost.

The bounds treat the proxy as calibrated for the applicants of the lender. If
it is not, they can miss the true disparity.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.config import CostConfig
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.thresholds import breakeven_pd
from credit_risk.features.engineering import build_xy
from credit_risk.models.linear import make_logistic

SCENARIOS = (
    "area only",
    "lower within area",
    "higher within area",
)


def _inputs(approved, proxy) -> tuple[np.ndarray, np.ndarray]:
    d, q = np.asarray(approved, dtype=float), np.asarray(proxy, dtype=float)
    if d.shape != q.shape or d.ndim != 1 or len(d) == 0:
        raise ValueError("approved and proxy must be vectors of the same length")
    if not np.isin(d, (0.0, 1.0)).all():
        raise ValueError("approved must contain only 0 and 1")
    if not ((q >= 0) & (q <= 1)).all():
        raise ValueError("proxy must be a probability")
    if not 0 < q.mean() < 1:
        raise ValueError("the proxy leaves one of the groups empty")
    return d, q


def true_disparity(approved, group) -> float:
    """Approval rate of the protected group minus that of the other applicants."""
    d, a = np.asarray(approved, dtype=float), np.asarray(group, dtype=bool)
    return float(d[a].mean() - d[~a].mean())


def threshold_estimate(approved, proxy, cutoff: float = 0.5) -> float:
    """Disparity with each applicant assigned to the group if ``proxy >= cutoff``."""
    d, q = _inputs(approved, proxy)
    assigned = q >= cutoff
    if assigned.all() or not assigned.any():
        return float("nan")
    return true_disparity(d, assigned)


def weighted_estimate(approved, proxy) -> float:
    """Disparity with each applicant counted in both groups, weighted by the proxy."""
    d, q = _inputs(approved, proxy)
    return float(np.average(d, weights=q) - np.average(d, weights=1 - q))


def within_band_gap(approved, proxy, group, n_bands: int = 20) -> float:
    """Mean approval gap between the groups at equal proxy, for known groups.

    Bands are weighted by :math:`q(1 - q)`, as they enter the error of the
    weighted estimate.
    """
    d, q = _inputs(approved, proxy)
    a, band = np.asarray(group, dtype=float), proxy_bands(q, n_bands)
    share, a_band, d_band = _band_means(d, a, band)
    _, joint, _ = _band_means(d, a * d, band)
    weight = share * a_band * (1 - a_band)
    return float((share @ (joint - a_band * d_band)) / weight.sum())


def proxy_bands(proxy, n_bands: int = 20) -> np.ndarray:
    """Band index of each applicant, by quantiles of the proxy."""
    q = np.asarray(proxy, dtype=float)
    edges = np.unique(np.quantile(q, np.linspace(0, 1, n_bands + 1)[1:-1]))
    return np.searchsorted(edges, q, side="right")


def _joint_range(
    share: np.ndarray, q: np.ndarray, d: np.ndarray, max_gap: float
) -> tuple[float, float]:
    """Range of P(D = 1, A = 1) over the bands."""
    middle, spread = q * d, max_gap * q * (1 - q)
    low = np.maximum.reduce([np.zeros_like(q), q + d - 1, middle - spread])
    high = np.minimum.reduce([q, d, middle + spread])
    return float(share @ low), float(share @ high)


def _band_means(
    d: np.ndarray, q: np.ndarray, band: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = np.bincount(band)
    kept = size > 0
    return (
        size[kept] / len(d),
        np.bincount(band, weights=q)[kept] / size[kept],
        np.bincount(band, weights=d)[kept] / size[kept],
    )


def _to_disparity(joint: float, share: float, rate: float) -> float:
    return (joint - share * rate) / (share * (1 - share))


def disparity_bounds(
    approved, proxy, max_gap: float = 1.0, n_bands: int = 20
) -> tuple[float, float]:
    """Bounds on the disparity given approvals and a calibrated proxy.

    Parameters
    ----------
    approved : array-like of 0 and 1
        Decision for each applicant.
    proxy : array-like
        Probability of belonging to the protected group.
    max_gap : float
        Largest difference in approval rate between the two groups within a
        proxy band that is considered possible. The default of 1 excludes
        nothing.
    n_bands : int
        Quantile bands of the proxy. Few bands give valid but wide bounds.
        With many, approval rates by band are noisy and the bounds too narrow.
    """
    if not 0 <= max_gap <= 1:
        raise ValueError("max_gap must be in [0, 1]")
    d, q = _inputs(approved, proxy)
    share, q_band, d_band = _band_means(d, q, proxy_bands(q, n_bands))
    low, high = _joint_range(share, q_band, d_band, max_gap)
    pi, rate = float(q.mean()), float(d.mean())
    return _to_disparity(low, pi, rate), _to_disparity(high, pi, rate)


def ratio_from_disparity(disparity: float, approval_rate: float, share: float) -> float:
    """Adverse impact ratio that goes with a disparity.

    With the approval rate and the group share known, the ratio of the two
    group approval rates is an increasing function of their difference, so
    bounds on one give bounds on the other.
    """
    protected = approval_rate + (1 - share) * disparity
    other = approval_rate - share * disparity
    # Rounding can leave a rate at a bound slightly below zero.
    return float(max(protected, 0.0) / other) if other > 1e-12 else float("inf")


def breakdown_gap(approved, proxy, n_bands: int = 20) -> float:
    """Smallest gap within proxy bands at which the sign of the disparity is open.

    Infinite if the data fix the sign without any assumption.
    """

    def margin(gap: float) -> float:
        low, high = disparity_bounds(approved, proxy, gap, n_bands)
        return max(low, -high)

    if margin(0.0) <= 0:
        return 0.0
    if margin(1.0) > 0:
        return float("inf")
    return float(brentq(margin, 0.0, 1.0, xtol=1e-6))


def proxy_report(
    approved,
    proxy,
    max_gaps: Sequence[float] = (0.05, 0.1, 1.0),
    n_bands: int = 20,
    n_boot: int = 500,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Estimates and bounds for one set of decisions with bootstrap intervals.

    Returns
    -------
    DataFrame
        One row per quantity with ``low`` and ``high`` (equal for the two point
        estimates), the interval from the lower limit of ``low`` to the upper
        limit of ``high``, and the adverse impact ratios of ``low`` and
        ``high``. The interval covers sampling of applicants and not error of
        the proxy.
    """
    d, q = _inputs(approved, proxy)

    def quantities(d: np.ndarray, q: np.ndarray) -> np.ndarray:
        threshold, weighted = threshold_estimate(d, q), weighted_estimate(d, q)
        rows = [(threshold, threshold), (weighted, weighted)]
        rows += [disparity_bounds(d, q, gap, n_bands) for gap in max_gaps]
        return np.array(rows)

    values = quantities(d, q)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, *values.shape))
    for b in range(n_boot):
        idx = rng.integers(len(d), size=len(d))
        draws[b] = quantities(d[idx], q[idx])
    tail = (1 - confidence) / 2
    names = ["threshold estimate", "weighted estimate"]
    names += [
        "bounds, no assumption" if gap == 1 else f"bounds, gap up to {gap:g}"
        for gap in max_gaps
    ]
    rate, share = float(d.mean()), float(q.mean())
    table = pd.DataFrame({"quantity": names, "low": values[:, 0], "high": values[:, 1]})
    table["ci_low"] = np.quantile(draws[:, :, 0], tail, axis=0)
    table["ci_high"] = np.quantile(draws[:, :, 1], 1 - tail, axis=0)
    for side in ("low", "high"):
        ratios = [ratio_from_disparity(v, rate, share) for v in table[side]]
        table[f"ratio_{side}"] = ratios
    # The threshold estimate uses its own group sizes, so this ratio is undefined.
    table.loc[0, ["ratio_low", "ratio_high"]] = np.nan
    return table


def proxy_population(
    n: int,
    scenario: str = "area only",
    proxy_r2: float = 0.5,
    group_share: float = 0.2,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic applicants with a hidden group and a proxy for it.

    The proxy follows a beta distribution with mean ``group_share`` and
    explains the share ``proxy_r2`` of the variance of group membership.
    Utilization rises and income falls with the proxy, as in areas of lower
    income. The scenarios differ in what happens at equal proxy values:

    - *area only*: the groups have the same inputs;
    - *lower within area*: the protected group has higher utilization;
    - *higher within area*: it has lower utilization.

    Returns
    -------
    DataFrame
        The benchmark columns with ``proxy`` and the hidden ``group``.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if not 0 < proxy_r2 < 1 or not 0 < group_share < 1:
        raise ValueError("proxy_r2 and group_share must be in (0, 1)")
    rng = np.random.default_rng([seed, 353])
    frame = make_synthetic(SyntheticSpec(n=n, base_rate=0.15, seed=seed))
    total = 1 / proxy_r2 - 1
    q = rng.beta(group_share * total, (1 - group_share) * total, size=n)
    group = rng.uniform(size=n) < q

    within = {"lower within area": 0.3, "higher within area": -0.3}.get(scenario, 0.0)
    shift = 0.25 * (q - group_share) + within * (group - q)
    frame["rev_util"] = np.clip(frame["rev_util"] + shift, 0, None)
    frame["monthly_inc"] = np.round(
        frame["monthly_inc"] * np.exp(-0.5 * (q - group_share))
    )
    return frame.assign(proxy=q, group=group.astype(int))


def proxy_study(
    cost: CostConfig,
    scenarios: Sequence[str] = SCENARIOS,
    proxy_r2: Sequence[float] = (0.3, 0.7),
    max_gap: float = 0.2,
    n: int = 20000,
    repeats: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """Estimates and bounds against the disparity that the hidden group shows.

    A logistic model without the group or the proxy is fitted once on other
    applicants, and everyone below the break-even PD is approved.

    Returns
    -------
    DataFrame
        Means over the repeats by scenario and proxy quality. ``within_gap`` is
        the true approval gap at equal proxy. ``covered`` and ``gap_covered``
        are the shares of repeats in which the bounds without an assumption
        and with the limit ``max_gap`` contain the truth.
    """
    X, y = build_xy(make_synthetic(SyntheticSpec(n=20000, base_rate=0.15, seed=seed)))
    model = make_pipeline(StandardScaler(), make_logistic(class_weight=None)).fit(X, y)
    cutoff = breakeven_pd(cost)
    rows = []
    for scenario in scenarios:
        for r2 in proxy_r2:
            for r in range(repeats):
                sample = proxy_population(n, scenario, r2, seed=seed + 1 + r)
                inputs, _ = build_xy(sample)
                d = model.predict_proba(inputs)[:, 1] < cutoff
                q = sample["proxy"]
                truth = true_disparity(d, sample["group"])
                gap_low, gap_high = disparity_bounds(d, q, max_gap)
                low, high = disparity_bounds(d, q)
                rows.append(
                    {
                        "scenario": scenario,
                        "proxy_r2": r2,
                        "within_gap": within_band_gap(d, q, sample["group"]),
                        "true": truth,
                        "threshold": threshold_estimate(d, q),
                        "weighted": weighted_estimate(d, q),
                        "gap_low": gap_low,
                        "gap_high": gap_high,
                        "gap_covered": float(gap_low <= truth <= gap_high),
                        "low": low,
                        "high": high,
                        "covered": float(low <= truth <= high),
                        "breakdown_gap": breakdown_gap(d, q),
                    }
                )
    table = pd.DataFrame(rows)
    return table.groupby(["scenario", "proxy_r2"], sort=False).mean().reset_index()
