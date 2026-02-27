"""H-measure with a cost distribution taken from the lending assumptions.

Rejecting a good borrower costs the margin and approving a defaulter costs the
loss given default. Let :math:`c = m / (m + \\mathrm{LGD})` be the share of the
first cost, which is also the break-even PD. Rejecting the riskiest applicants
first, with :math:`R_1(t)` and :math:`R_0(t)` the fractions of defaulters and
good borrowers rejected, the expected loss per applicant is

.. math:: Q(t; c) = c\\, \\pi_0 R_0(t) + (1 - c)\\, \\pi_1 \\{1 - R_1(t)\\}.

The H-measure (Hand, 2009) averages the loss at the best cut-off over a
distribution of ``c`` and compares it with the loss of a model that cannot
rank, which rejects everyone or no one, whichever is cheaper:

.. math:: H = 1 - \\frac{E_c[\\min_t Q(t; c)]}
                        {E_c[\\min\\{c\\,\\pi_0, (1 - c)\\,\\pi_1\\}]}.

AUC can be written in the same form, but with a distribution of ``c`` that
depends on the score distribution of the model, so two models are compared
under different costs. Here the distribution is the same for all models. With
a Beta distribution the integral over each interval on which one cut-off is
optimal has a closed form in the incomplete beta function.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta, norm
from sklearn.metrics import roc_auc_score

from credit_risk.evaluation.bootstrap import bootstrap_indices
from credit_risk.evaluation.emp import (
    EMPParams,
    _priors,
    expected_maximum_profit,
    roc_hull,
)


@dataclass(frozen=True)
class CostDistribution:
    """Beta distribution of the break-even PD ``c``."""

    a: float
    b: float

    def __post_init__(self) -> None:
        if self.a <= 0 or self.b <= 0:
            raise ValueError("a and b must be positive")

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    @property
    def std(self) -> float:
        total = self.a + self.b
        return float(np.sqrt(self.mean * (1 - self.mean) / (total + 1)))

    def interval(self, level: float = 0.9) -> tuple[float, float]:
        """Central interval holding ``level`` of the distribution."""
        lo, hi = beta.ppf([(1 - level) / 2, (1 + level) / 2], self.a, self.b)
        return float(lo), float(hi)


def prior_costs(prior: float) -> CostDistribution:
    """Default of Hand and Anagnostopoulos (2014), with its mode at ``prior``.

    It stands for no knowledge of the costs beyond the belief that missing a
    member of the rarer class is the more serious error.
    """
    return CostDistribution(1 + prior, 2 - prior)


def _beta_quantiles(mean: float, std: float, size: int) -> np.ndarray:
    if not 0 < mean < 1 or std < 0 or std**2 >= mean * (1 - mean):
        raise ValueError("a share needs 0 < mean < 1 and std**2 < mean * (1 - mean)")
    if std == 0:
        return np.full(size, mean)
    total = mean * (1 - mean) / std**2 - 1
    grid = (np.arange(size) + 0.5) / size
    return beta.ppf(grid, mean * total, (1 - mean) * total)


def lending_costs(
    lgd: float, margin: float, lgd_std: float, margin_std: float, size: int = 400
) -> CostDistribution:
    """Distribution of ``c`` implied by uncertain LGD and margin.

    LGD and margin are independent Beta variables with the given means and
    standard deviations. The moments of ``m / (m + LGD)`` are computed on a
    grid of their quantiles and matched by a Beta distribution.
    """
    if lgd_std == 0 and margin_std == 0:
        raise ValueError("lgd_std and margin_std cannot both be zero")
    loss = _beta_quantiles(lgd, lgd_std, size)[:, None]
    gain = _beta_quantiles(margin, margin_std, size)[None, :]
    c = gain / (gain + loss)
    mean, var = float(c.mean()), float(c.var())
    total = mean * (1 - mean) / var - 1
    return CostDistribution(mean * total, (1 - mean) * total)


def _expected_loss(
    r0: np.ndarray, r1: np.ndarray, pi0: float, pi1: float, costs: CostDistribution
) -> float:
    d0, d1 = pi0 * np.diff(r0), pi1 * np.diff(r1)
    # Rejecting one more hull segment pays while c is below d1 / (d0 + d1).
    edges = np.r_[1.0, d1 / (d0 + d1), 0.0]
    mass = -np.diff(beta.cdf(edges, costs.a, costs.b))
    first_moment = -costs.mean * np.diff(beta.cdf(edges, costs.a + 1, costs.b))
    loss = pi0 * r0 * first_moment + pi1 * (1 - r1) * (mass - first_moment)
    return float(loss.sum())


def h_measure(
    y_true,
    pd_hat,
    costs: CostDistribution | None = None,
    prior: float | None = None,
) -> float:
    """H-measure of a score, between 0 (no ranking) and 1 (perfect).

    Parameters
    ----------
    y_true, pd_hat
        Labels (1 = default) and predicted PDs or any increasing score.
    costs
        Distribution of the break-even PD. By default :func:`prior_costs` of
        the default rate in use.
    prior
        Default rate of the target portfolio; the sample rate if omitted.
    """
    y = np.asarray(y_true, dtype=int)
    pi0, pi1 = _priors(y, prior)
    costs = costs or prior_costs(pi1)
    r0, r1 = roc_hull(y, pd_hat)
    trivial = np.array([0.0, 1.0])
    reference = _expected_loss(trivial, trivial, pi0, pi1, costs)
    return 1.0 - _expected_loss(r0, r1, pi0, pi1, costs) / reference


def h_table(
    scored: Mapping[str, np.ndarray],
    y_true,
    costs: CostDistribution,
    prior: float | None = None,
    emp_params: EMPParams | None = None,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """AUC, H-measure and EMP of several models on the same applicants.

    ``h_prior`` uses the default distribution and ``h`` the one given. The
    interval is for the difference in ``h`` from the model with the highest
    value, from stratified bootstrap samples shared by all models.
    """
    y = np.asarray(y_true, dtype=int)
    point = {m: h_measure(y, s, costs, prior) for m, s in scored.items()}
    best = max(point, key=lambda m: point[m])
    indices = bootstrap_indices(y, n_boot, stratified=True, seed=seed)
    reps = {
        m: np.array([h_measure(y[i], s[i], costs, prior) for i in indices])
        for m, s in scored.items()
    }
    rows = []
    for m, s in scored.items():
        low, high = np.quantile(reps[m] - reps[best], [alpha / 2, 1 - alpha / 2])
        rows.append(
            {
                "model": m,
                "roc_auc": float(roc_auc_score(y, s)),
                "h_prior": h_measure(y, s, prior=prior),
                "h": point[m],
                "h_diff_vs_best": point[m] - point[best],
                "diff_ci_low": float(low),
                "diff_ci_high": float(high),
                "emp": expected_maximum_profit(y, s, emp_params, prior).emp,
            }
        )
    table = pd.DataFrame(rows)
    for column in ("roc_auc", "h", "emp"):
        table[f"rank_{column}"] = (
            table[column].rank(ascending=False, method="min").astype(int)
        )
    return table.sort_values("h", ascending=False).reset_index(drop=True)


def crossing_scores(
    n: int = 100_000,
    base_rate: float = 0.15,
    auc: float = 0.78,
    spreads: tuple[float, ...] = (0.6, 1.0, 1.6),
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Binormal scores with one AUC and ROC curves that cross.

    Good borrowers score :math:`N(0, 1)` and defaulters
    :math:`N(\\mu, s^2)` with :math:`\\mu = \\Phi^{-1}(A) \\sqrt{1 + s^2}`,
    which gives AUC ``A`` for every spread ``s``. A large spread puts some
    defaulters far above all good borrowers and leaves others among them; a
    small spread clears the low scores of defaulters instead. All scores use
    the same normal draws.
    """
    if not 0.5 < auc < 1:
        raise ValueError("auc must be in (0.5, 1)")
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[: round(n * base_rate)] = 1
    z = rng.normal(size=n)
    scores = {
        f"spread {s:g}": np.where(y == 1, norm.ppf(auc) * np.sqrt(1 + s**2) + s * z, z)
        for s in spreads
    }
    return y, scores
