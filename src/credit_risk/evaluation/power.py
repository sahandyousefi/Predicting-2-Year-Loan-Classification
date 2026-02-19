"""Power of the validation tests and the sample sizes they need.

A validation test that cannot reject is only informative if it had a fair
chance to. Two tests are covered:

* a one-sided test that the AUC on a validation sample is below the
  development AUC ``A_0``. With the Hanley and McNeil (1982) variance

  .. math::

      V(A) = \\frac{A(1-A) + (n_1-1)(Q_1-A^2) + (n_0-1)(Q_2-A^2)}{n_1 n_0},
      \\quad Q_1 = \\frac{A}{2-A}, \\quad Q_2 = \\frac{2A^2}{1+A},

  where ``n_1`` counts defaults and ``n_0`` non-defaults, the power against
  a true AUC ``A_1 < A_0`` at level ``alpha`` is
  ``Phi((A_0 - A_1 - z_{1-alpha} sqrt(V(A_0))) / sqrt(V(A_1)))``;
* the one-sided exact binomial test that a grade's default rate exceeds its
  PD ``p_0``, with power against a true rate ``m p_0``. Power is computed
  from the exact critical value, so it is not monotone in the number of
  obligors; the sample size reported is the smallest that reaches the
  target.

Both assume independent outcomes. Default correlation widens the
distribution of the default count, so the binomial test rejects a correct PD
more often than ``alpha`` and the sample sizes here are lower bounds
(Basel Committee on Banking Supervision, 2005).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

from credit_risk.evaluation.delong import auc_confidence_interval


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Standard error of an AUC estimate (Hanley and McNeil, 1982)."""
    if not 0 < auc < 1:
        raise ValueError("auc must be in (0, 1)")
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (
        auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)
    ) / (n_pos * n_neg)
    return float(np.sqrt(var))


def auc_drop_power(
    auc0: float, auc1: float, n_pos: int, n_neg: int, alpha: float = 0.05
) -> float:
    """Power of the one-sided test of ``AUC < auc0`` when the true AUC is ``auc1``."""
    se0 = hanley_mcneil_se(auc0, n_pos, n_neg)
    se1 = hanley_mcneil_se(auc1, n_pos, n_neg)
    return float(norm.cdf((auc0 - auc1 - norm.ppf(1 - alpha) * se0) / se1))


def defaults_for_auc_drop(
    auc0: float,
    auc1: float,
    default_rate: float,
    power: float = 0.8,
    alpha: float = 0.05,
    max_defaults: int = 10**7,
) -> int:
    """Smallest number of defaults for which the AUC test reaches ``power``.

    The number of non-defaults follows from the default rate of the
    validation sample.
    """
    if not 0 < default_rate < 1:
        raise ValueError("default_rate must be in (0, 1)")
    ratio = (1 - default_rate) / default_rate

    def achieved(n_pos: int) -> float:
        return auc_drop_power(auc0, auc1, n_pos, max(2, int(np.ceil(ratio * n_pos))))

    lo, hi = 2, 2
    while achieved(hi) < power:
        lo, hi = hi, hi * 2
        if hi > max_defaults:
            raise ValueError("power not reached within max_defaults")
    # Power increases with the sample in this approximation, so bisect.
    while lo < hi:
        mid = (lo + hi) // 2
        if achieved(mid) >= power:
            hi = mid
        else:
            lo = mid + 1
    return hi


def simulated_auc_drop_power(
    auc0: float,
    auc1: float,
    n_pos: int,
    n_neg: int,
    alpha: float = 0.05,
    n_sim: int = 500,
    seed: int = 0,
) -> float:
    """Power of the same test by simulation, with DeLong standard errors.

    Scores are binormal with equal variances, so that the true AUC is
    ``Phi(delta / sqrt(2)) = auc1``. This checks the closed form, whose
    variance assumes exponential score distributions.
    """
    rng = np.random.default_rng(seed)
    delta = np.sqrt(2) * norm.ppf(auc1)
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
    crit = norm.ppf(1 - alpha)
    rejected = 0
    for _ in range(n_sim):
        score = np.r_[rng.normal(delta, 1, n_pos), rng.normal(0, 1, n_neg)]
        auc, low, high = auc_confidence_interval(y, score, alpha=0.05)
        se = (high - low) / (2 * norm.ppf(0.975))
        rejected += (auc - auc0) / max(se, 1e-12) < -crit
    return rejected / n_sim


def binomial_power(
    n: int | np.ndarray, pd0: float, multiplier: float, alpha: float = 0.05
) -> np.ndarray:
    """Power of the exact one-sided binomial test against ``multiplier * pd0``.

    The test rejects when the default count exceeds ``k``, the smallest count
    with ``P(X > k | pd0) <= alpha``.
    """
    n_arr = np.asarray(n)
    pd1 = min(multiplier * pd0, 1.0)
    k = binom.isf(alpha, n_arr, pd0)
    return np.asarray(binom.sf(k, n_arr, pd1), float)


def obligors_for_binomial(
    pd0: float,
    multiplier: float,
    power: float = 0.8,
    alpha: float = 0.05,
    max_n: int = 10**7,
) -> int:
    """Smallest number of obligors in a grade for which the test reaches ``power``."""
    if not 0 < pd0 < 1 or multiplier <= 1:
        raise ValueError("require 0 < pd0 < 1 and multiplier > 1")
    pd1 = min(multiplier * pd0, 1.0)
    # The normal approximation gives the scale; the exact search starts below
    # it because discreteness can make the exact test reach power earlier.
    z = norm.ppf(1 - alpha) * np.sqrt(pd0 * (1 - pd0)) + norm.ppf(power) * np.sqrt(
        pd1 * (1 - pd1)
    )
    approx = int(np.ceil((z / (pd1 - pd0)) ** 2))
    start = max(1, approx // 2)
    while start <= max_n:
        stop = min(max_n, start + max(1000, approx))
        grid = np.arange(start, stop + 1)
        hits = np.flatnonzero(binomial_power(grid, pd0, multiplier, alpha) >= power)
        if hits.size:
            return int(grid[hits[0]])
        start = stop + 1
    raise ValueError("power not reached within max_n")


def auc_power_table(
    aucs: Sequence[float],
    drops: Sequence[float],
    default_rates: Sequence[float],
    power: float = 0.8,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Defaults and total sample needed to detect each AUC drop."""
    rows = []
    for auc0 in aucs:
        for drop in drops:
            for rate in default_rates:
                d = defaults_for_auc_drop(auc0, auc0 - drop, rate, power, alpha)
                rows.append(
                    {
                        "auc": auc0,
                        "drop": drop,
                        "default_rate": rate,
                        "defaults": d,
                        "sample": int(np.ceil(d / rate)),
                    }
                )
    return pd.DataFrame(rows)


def binomial_power_table(
    pds: Sequence[float],
    multipliers: Sequence[float],
    power: float = 0.8,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Obligors and expected defaults needed to detect each PD understatement."""
    rows = []
    for pd0 in pds:
        for m in multipliers:
            n = obligors_for_binomial(pd0, m, power, alpha)
            rows.append(
                {
                    "pd": pd0,
                    "multiplier": m,
                    "obligors": n,
                    "expected_defaults": round(n * pd0, 1),
                }
            )
    return pd.DataFrame(rows)


def grade_power(
    report: pd.DataFrame,
    multiplier: float = 1.5,
    power: float = 0.8,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Power of each grade's binomial test at its observed size.

    Parameters
    ----------
    report
        Output of :func:`credit_risk.portfolio.master_scale.grade_report`,
        with ``grade``, ``n`` and ``mean_pd``.
    multiplier
        Understatement to detect: the true default rate is ``multiplier``
        times the grade PD.
    """
    rows = []
    for row in report.itertuples():
        n, pd0 = int(row.n), float(row.mean_pd)
        valid = n > 0 and 0 < pd0 < 1 / multiplier
        rows.append(
            {
                "grade": row.grade,
                "n": n,
                "mean_pd": pd0,
                "power": float(binomial_power(n, pd0, multiplier, alpha))
                if valid
                else float("nan"),
                "obligors_needed": obligors_for_binomial(pd0, multiplier, power, alpha)
                if valid
                else None,
            }
        )
    return pd.DataFrame(rows)
