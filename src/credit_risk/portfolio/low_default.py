"""Upper confidence bounds for the PDs of low-default grades.

The default rate of a grade with few or no defaults says little about its PD,
and a rate of zero cannot be used in capital or pricing. Pluto and Tasche
(2006) bound the PD of each grade from above with the most prudent estimation
principle: assuming only that the grades are ordered by risk, the PD of grade
``g`` is largest when every worse grade has the same PD, so the bound for ``g``
uses the accounts and defaults of ``g`` and all worse grades.

With ``N`` pooled accounts and ``D`` defaults, the bound at confidence
:math:`\\gamma` is the PD at which at most ``D`` defaults have probability
:math:`1 - \\gamma`. For independent defaults this is the upper Clopper-Pearson
limit. With a common factor the binomial probability is averaged over the
factor of the Vasicek model, which widens the bound, because a good year can
explain a low count even when the PD is high.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import beta, binom, norm

from credit_risk.portfolio.capital import (
    BASEL_II_PD_FLOOR,
    capital_requirement,
    conditional_pd,
)

# Quadrature over the common factor. An even grid is used instead of
# Gauss-Hermite nodes because the integrand can fall from one to zero over a
# short range when the pool is large.
_Z = np.linspace(-8, 8, 801)
_W = norm.pdf(_Z) / norm.pdf(_Z).sum()


def _validate(accounts, defaults) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(accounts, dtype=int)
    d = np.asarray(defaults, dtype=int)
    if n.ndim != 1 or n.shape != d.shape or len(n) == 0:
        raise ValueError("accounts and defaults must be vectors of the same length")
    if np.any(n <= 0) or np.any(d < 0) or np.any(d > n):
        raise ValueError("require accounts > 0 and 0 <= defaults <= accounts")
    return n, d


def few_defaults_probability(pd_: float, n: int, d: int, rho: float = 0.0) -> float:
    """Probability of at most ``d`` defaults among ``n`` accounts."""
    if rho == 0:
        return float(binom.cdf(d, n, pd_))
    return float(_W @ binom.cdf(d, n, conditional_pd(pd_, rho, _Z)))


def upper_pd(n: int, d: int, confidence: float = 0.9, rho: float = 0.0) -> float:
    """Upper confidence bound for the common PD of ``n`` accounts.

    Parameters
    ----------
    n, d
        Accounts and defaults of the pool in one period.
    confidence
        One-sided confidence level.
    rho
        Asset correlation of the one-factor model; zero for independence.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if not 0 <= rho < 1:
        raise ValueError("rho must be in [0, 1)")
    if d >= n:
        return 1.0
    independent = float(beta.ppf(confidence, d + 1, n - d))
    if rho == 0:
        return independent

    def excess(x: float) -> float:
        return few_defaults_probability(float(norm.cdf(x)), n, d, rho) - (
            1 - confidence
        )

    # Solved on the probit scale, where small PDs are well separated.
    return float(norm.cdf(brentq(excess, -8, 8, xtol=1e-10)))


def prudent_pds(
    accounts: Sequence[int] | np.ndarray,
    defaults: Sequence[int] | np.ndarray,
    confidence: float = 0.9,
    rho: float = 0.0,
) -> np.ndarray:
    """Most prudent PD bound per grade, with grades from best to worst.

    Without defaults the bounds increase from the best to the worst grade,
    because the pools shrink. When a better grade has an unusual number of
    defaults its pooled bound can exceed that of the next grade; the running
    maximum restores the assumed order.
    """
    n, d = _validate(accounts, defaults)
    pooled_n = np.cumsum(n[::-1])[::-1]
    pooled_d = np.cumsum(d[::-1])[::-1]
    bounds = [
        upper_pd(int(a), int(b), confidence, rho) for a, b in zip(pooled_n, pooled_d)
    ]
    return np.maximum.accumulate(bounds)


def scale_to_rate(pds, accounts, target: float) -> np.ndarray:
    """Scale grade PDs so that their account-weighted mean equals ``target``.

    The bounds of all grades together overstate the portfolio PD, since each
    assumes the worst case for its own grade. Pluto and Tasche rescale them to
    the portfolio default rate or to its upper bound, which keeps the relative
    differences between grades.
    """
    p = np.asarray(pds, dtype=float)
    n = np.asarray(accounts, dtype=float)
    if not 0 < target < 1:
        raise ValueError("target must be in (0, 1)")
    return np.minimum(p * target / np.average(p, weights=n), 1.0)


def low_default_table(
    accounts: Sequence[int] | np.ndarray,
    defaults: Sequence[int] | np.ndarray,
    confidence: float = 0.9,
    rho: float = 0.12,
    lgd: float = 0.45,
    asset_class: str = "other_retail",
    labels: Sequence[str] | None = None,
) -> pd.DataFrame:
    """PD estimates per grade and the IRB capital they lead to.

    ``scaled`` is the correlated bound rescaled to the upper bound of the
    portfolio PD under the same correlation. Capital is per unit of exposure,
    with the regulatory PD floor applied to every estimate.
    """
    n, d = _validate(accounts, defaults)
    portfolio = upper_pd(int(n.sum()), int(d.sum()), confidence, rho)
    correlated = prudent_pds(n, d, confidence, rho)
    estimates = {
        "observed": d / n,
        "independent": prudent_pds(n, d, confidence),
        "correlated": correlated,
        "scaled": scale_to_rate(correlated, n, portfolio),
    }
    table = pd.DataFrame(
        {
            "grade": labels or [f"G{k + 1}" for k in range(len(n))],
            "accounts": n,
            "defaults": d,
            **{f"pd_{name}": p for name, p in estimates.items()},
        }
    )
    for name, p in estimates.items():
        table[f"k_{name}"] = capital_requirement(
            p, lgd, asset_class, pd_floor=BASEL_II_PD_FLOOR
        )
    return table


def coverage_study(
    accounts: Sequence[int] | np.ndarray,
    true_pds: Sequence[float],
    confidence: float = 0.9,
    rhos: Sequence[float] = (0.0, 0.12),
    assumed: Sequence[float] = (0.0, 0.12),
    n_sim: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Share of simulated years in which the bounds hold.

    One year of defaults is drawn per replicate from the one-factor model with
    each correlation in ``rhos``, and the bounds are computed with each
    correlation in ``assumed``. The result has one row per combination with
    the coverage of every grade and of all grades at once.
    """
    n = np.asarray(accounts, dtype=int)
    p = np.asarray(true_pds, dtype=float)
    if n.shape != p.shape or np.any(np.diff(p) < 0):
        raise ValueError("true_pds must match accounts and increase with the grade")
    rng = np.random.default_rng(seed)
    rows = []
    for rho in rhos:
        z = rng.normal(size=(n_sim, 1))
        draws = rng.binomial(n, conditional_pd(p, rho, z))
        cases, index = np.unique(draws, axis=0, return_inverse=True)
        for rho_assumed in assumed:
            cache: dict[tuple[int, int], float] = {}
            pools = np.cumsum(n[::-1])[::-1]
            held = np.empty((len(cases), len(n)), dtype=bool)
            for i, case in enumerate(cases):
                bounds = []
                for pool, count in zip(pools, np.cumsum(case[::-1])[::-1]):
                    key = (int(pool), int(count))
                    if key not in cache:
                        cache[key] = upper_pd(*key, confidence, rho_assumed)
                    bounds.append(cache[key])
                held[i] = np.maximum.accumulate(bounds) >= p
            held = held[np.ravel(index)]
            rows.append(
                {
                    "rho_true": rho,
                    "rho_assumed": rho_assumed,
                    **{f"G{k + 1}": held[:, k].mean() for k in range(len(n))},
                    "all_grades": held.all(axis=1).mean(),
                }
            )
    return pd.DataFrame(rows)
