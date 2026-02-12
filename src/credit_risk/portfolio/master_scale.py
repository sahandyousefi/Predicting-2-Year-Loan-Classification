"""PD master scale and grade-level calibration tests.

A master scale maps continuous PDs to a small number of rating grades, each
with a fixed PD band. Banks report, price and set limits by grade, and
supervisors review calibration grade by grade. Two one-sided tests are
provided for each grade, both with the null hypothesis that the grade PD is
correct and the alternative that it underestimates risk:

* the exact binomial test, :math:`p = \\Pr(D \\ge d \\mid n, \\bar p)`;
* the Jeffreys test, :math:`p = F_{\\mathrm{Beta}}(\\bar p; d + 1/2,
  n - d + 1/2)`, which uses the Jeffreys posterior of the default rate.

Both assume independent defaults within a grade. Correlated defaults make
them too strict in bad years and too lenient in good ones, so a rejection is
a flag for review, not a verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

PD_FLOOR = 0.0003  # Basel IRB floor for corporate and retail PDs


@dataclass(frozen=True)
class MasterScale:
    """Rating grades defined by increasing upper PD bounds.

    Grade ``k`` holds PDs in ``(upper[k-1], upper[k]]``; the first grade
    starts at zero and the last ends at one.
    """

    labels: tuple[str, ...]
    upper: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.labels) != len(self.upper) or len(self.labels) < 2:
            raise ValueError("labels and upper must have the same length >= 2")
        u = np.asarray(self.upper)
        if not (np.all(np.diff(u) > 0) and u[0] > 0 and u[-1] == 1.0):
            raise ValueError("upper bounds must increase strictly and end at 1")

    @property
    def lower(self) -> tuple[float, ...]:
        return (0.0, *self.upper[:-1])

    @property
    def midpoints(self) -> np.ndarray:
        """Geometric mean of each band, with the PD floor as first lower bound."""
        lo = np.maximum(np.asarray(self.lower), PD_FLOOR)
        return np.sqrt(lo * np.asarray(self.upper))

    def assign(self, pd_hat) -> np.ndarray:
        """Grade index (0 is the best grade) for each PD."""
        p = np.clip(np.asarray(pd_hat, dtype=float), 0.0, 1.0)
        return np.searchsorted(np.asarray(self.upper), p, side="left")

    def grade(self, pd_hat) -> np.ndarray:
        """Grade label for each PD."""
        return np.asarray(self.labels, dtype=object)[self.assign(pd_hat)]


def geometric_scale(
    n_grades: int = 10, pd_min: float = PD_FLOOR, pd_max: float = 0.5
) -> MasterScale:
    """Master scale whose band boundaries are equally spaced in log PD.

    The first boundary is ``pd_min`` and the second-to-last is ``pd_max``;
    the last grade covers ``(pd_max, 1]``. Log spacing gives roughly constant
    relative width per grade, which is the usual design because default rates
    span several orders of magnitude.
    """
    if n_grades < 3:
        raise ValueError("n_grades must be at least 3")
    if not 0 < pd_min < pd_max < 1:
        raise ValueError("require 0 < pd_min < pd_max < 1")
    inner = np.geomspace(pd_min, pd_max, n_grades - 1)
    upper = (*(float(x) for x in inner), 1.0)
    labels = tuple(f"G{k + 1:02d}" for k in range(n_grades))
    return MasterScale(labels=labels, upper=upper)


def binomial_pvalue(defaults: int, n: int, pd: float) -> float:
    """One-sided exact binomial p-value for underestimation of ``pd``."""
    if n == 0:
        return float("nan")
    return float(binom.sf(defaults - 1, n, pd))


def jeffreys_pvalue(defaults: int, n: int, pd: float) -> float:
    """One-sided Jeffreys p-value for underestimation of ``pd``."""
    if n == 0:
        return float("nan")
    return float(beta.cdf(pd, defaults + 0.5, n - defaults + 0.5))


def grade_report(
    y_true, pd_hat, scale: MasterScale, alpha: float = 0.05
) -> pd.DataFrame:
    """Counts, default rates and calibration tests per grade.

    The grade PD is the mean model PD of the accounts in the grade. Grades
    without accounts are kept with ``n = 0`` so that gaps in the scale are
    visible.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pd_hat, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and pd_hat must have the same shape")
    idx = scale.assign(p)
    rows = []
    for k, label in enumerate(scale.labels):
        mask = idx == k
        n, d = int(mask.sum()), int(y[mask].sum())
        pd_bar = float(p[mask].mean()) if n else float("nan")
        p_bin = binomial_pvalue(d, n, pd_bar) if n else float("nan")
        p_jef = jeffreys_pvalue(d, n, pd_bar) if n else float("nan")
        rows.append(
            {
                "grade": label,
                "pd_lower": scale.lower[k],
                "pd_upper": scale.upper[k],
                "n": n,
                "share": n / len(y) if len(y) else float("nan"),
                "defaults": d,
                "default_rate": d / n if n else float("nan"),
                "mean_pd": pd_bar,
                "binomial_p": p_bin,
                "jeffreys_p": p_jef,
                "reject_binomial": bool(n and p_bin < alpha),
                "reject_jeffreys": bool(n and p_jef < alpha),
            }
        )
    return pd.DataFrame(rows)


def is_monotonic(report: pd.DataFrame, min_n: int = 1) -> bool:
    """Whether observed default rates do not decrease from grade to grade.

    Grades with fewer than ``min_n`` accounts are ignored, since their rates
    are too noisy to judge the order.
    """
    rates = report.loc[report["n"] >= min_n, "default_rate"].to_numpy()
    return bool(np.all(np.diff(rates) >= 0))
