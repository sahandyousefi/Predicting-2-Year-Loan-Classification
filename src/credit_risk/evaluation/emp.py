"""Expected maximum profit (EMP) for credit scoring models.

Applicants are rejected in decreasing order of PD. Rejecting a defaulter
avoids the loss :math:`\\lambda`, the fraction of the loan lost at default;
rejecting a good borrower forgoes the return ``roi``. With class priors
:math:`\\pi_1` (default) and :math:`\\pi_0`, and :math:`R_1(t)`, :math:`R_0(t)`
the fractions of defaulters and good borrowers rejected at cut-off ``t``, the
profit per applicant relative to approving everyone is

.. math:: P(t; \\lambda) = \\lambda \\pi_1 R_1(t) - \\mathrm{roi}\\, \\pi_0 R_0(t).

The EMP is :math:`E_\\lambda[\\max_t P(t; \\lambda)]`, where :math:`\\lambda`
has a point mass ``p0`` at 0, a point mass ``p1`` at 1 and is uniform on
(0, 1) otherwise (Verbraken et al., 2014). The maximum over cut-offs is
attained on the upper convex hull of the ROC curve, so the integral is
computed exactly from the hull vertices. The expected rejection rate at the
optimal cut-offs is reported with it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from credit_risk.evaluation.bootstrap import bootstrap_indices


@dataclass(frozen=True)
class EMPParams:
    """Distribution of the loss fraction and the return on a good loan.

    The defaults are those of Verbraken et al. (2014).
    """

    p0: float = 0.55
    p1: float = 0.1
    roi: float = 0.2644

    def __post_init__(self) -> None:
        if self.p0 < 0 or self.p1 < 0 or self.p0 + self.p1 > 1:
            raise ValueError("p0 and p1 must be non-negative with p0 + p1 <= 1")
        if self.roi <= 0:
            raise ValueError("roi must be positive")


@dataclass(frozen=True)
class EMPResult:
    emp: float
    rejection_rate: float

    @property
    def approval_rate(self) -> float:
        return 1.0 - self.rejection_rate


def roc_hull(y_true, pd_hat) -> tuple[np.ndarray, np.ndarray]:
    """Upper convex hull of the ROC curve as ``(R0, R1)`` vertices.

    Rejecting the highest PDs first, ``R1`` is the fraction of defaulters and
    ``R0`` the fraction of good borrowers rejected. Tied PDs are rejected
    together. The hull starts at (0, 0) and ends at (1, 1).
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pd_hat, dtype=float)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("both classes must be present")
    order = np.argsort(-p, kind="mergesort")
    p_sorted, y_sorted = p[order], y[order]
    last_of_tie = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    r1 = np.r_[0.0, np.cumsum(y_sorted)[last_of_tie] / n1]
    r0 = np.r_[0.0, np.cumsum(1 - y_sorted)[last_of_tie] / n0]
    hull: list[int] = []
    for i in range(len(r0)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            cross = (r0[b] - r0[a]) * (r1[i] - r1[a]) - (r1[b] - r1[a]) * (
                r0[i] - r0[a]
            )
            if cross >= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return r0[hull], r1[hull]


def _priors(y: np.ndarray, prior: float | None) -> tuple[float, float]:
    pi1 = float(y.mean()) if prior is None else float(prior)
    if not 0 < pi1 < 1:
        raise ValueError("the default prior must be in (0, 1)")
    return 1.0 - pi1, pi1


def expected_maximum_profit(
    y_true,
    pd_hat,
    params: EMPParams | None = None,
    prior: float | None = None,
) -> EMPResult:
    """EMP per applicant, in units of the loan amount.

    Parameters
    ----------
    y_true, pd_hat
        Labels (1 = default) and predicted PDs.
    params
        Distribution of the loss fraction and the return on investment.
    prior
        Default rate of the target portfolio. By default the sample rate is
        used; give the portfolio rate when the sample was drawn with other
        class proportions, as in a balanced benchmark.
    """
    params = params or EMPParams()
    y = np.asarray(y_true, dtype=int)
    pi0, pi1 = _priors(y, prior)
    r0, r1 = roc_hull(y, pd_hat)
    d0, d1 = np.diff(r0), np.diff(r1)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Loss fraction above which the next hull vertex becomes optimal.
        breaks = np.where(d1 > 0, params.roi * pi0 * d0 / (pi1 * d1), np.inf)
    lower = np.clip(np.r_[0.0, breaks], 0.0, 1.0)
    upper = np.clip(np.r_[breaks, np.inf], 0.0, 1.0)
    width = upper - lower
    uniform = 1.0 - params.p0 - params.p1
    profit = pi1 * r1 * (upper**2 - lower**2) / 2 - params.roi * pi0 * r0 * width
    rejected = pi0 * r0 + pi1 * r1

    at_one = pi1 * r1 - params.roi * pi0 * r0
    best = int(np.argmax(at_one))
    emp = uniform * profit.sum() + params.p1 * at_one[best]
    rate = uniform * (rejected * width).sum() + params.p1 * rejected[best]
    return EMPResult(emp=float(emp), rejection_rate=float(rate))


def emp_table(
    scored: Mapping[str, np.ndarray],
    y_true,
    params: EMPParams | None = None,
    prior: float | None = None,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """EMP and AUC of several models on the same applicants, with rankings.

    Intervals for EMP and for its difference from the model with the highest
    EMP come from shared stratified bootstrap samples, so the differences are
    paired.
    """
    y = np.asarray(y_true, dtype=int)
    names = list(scored)
    point = {m: expected_maximum_profit(y, scored[m], params, prior) for m in names}
    best = max(names, key=lambda m: point[m].emp)
    indices = bootstrap_indices(y, n_boot, stratified=True, seed=seed)
    reps = {
        m: np.array(
            [
                expected_maximum_profit(y[i], scored[m][i], params, prior).emp
                for i in indices
            ]
        )
        for m in names
    }
    q = [alpha / 2, 1 - alpha / 2]
    rows = []
    for m in names:
        diff = reps[m] - reps[best]
        lo, hi = np.quantile(reps[m], q)
        dlo, dhi = np.quantile(diff, q)
        rows.append(
            {
                "model": m,
                "roc_auc": float(roc_auc_score(y, scored[m])),
                "emp": point[m].emp,
                "emp_ci_low": float(lo),
                "emp_ci_high": float(hi),
                "emp_diff_vs_best": point[m].emp - point[best].emp,
                "diff_ci_low": float(dlo),
                "diff_ci_high": float(dhi),
                "approval_rate": point[m].approval_rate,
            }
        )
    table = pd.DataFrame(rows)
    table["rank_auc"] = table["roc_auc"].rank(ascending=False, method="min")
    table["rank_emp"] = table["emp"].rank(ascending=False, method="min")
    return table.sort_values("emp", ascending=False).reset_index(drop=True)
