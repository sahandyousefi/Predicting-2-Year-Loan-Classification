"""Portfolio loss distribution under the Vasicek one-factor model.

Each simulation draws the systematic factor :math:`Z`, computes every
obligor's conditional PD and draws defaults independently given :math:`Z`.
Unlike the IRB formula this keeps name concentration, so the simulated
quantile exceeds the granular (infinitely diversified) quantile for small
portfolios and converges to it as the number of obligors grows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom, norm

from credit_risk.portfolio.capital import asset_correlation, conditional_pd


def _as_vector(x, n: int, name: str) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(x, dtype=float), (n,)).copy()
    if np.any(arr < 0):
        raise ValueError(f"{name} must be non-negative")
    return arr


def simulate_losses(
    pd_hat,
    lgd=0.45,
    ead=1.0,
    rho=None,
    asset_class: str = "other_retail",
    n_sims: int = 10_000,
    seed: int = 0,
    batch_size: int = 500,
    z_shift: float = 0.0,
) -> np.ndarray:
    """Simulated portfolio losses, one value per scenario.

    Parameters
    ----------
    pd_hat : array-like
        Unconditional PD of each exposure.
    lgd, ead : float or array-like
        Loss given default and exposure at default per exposure.
    rho : float, array-like or None
        Asset correlation. ``None`` uses the Basel correlation of
        ``asset_class``.
    n_sims : int
        Number of scenarios.
    seed : int
        Random seed.
    batch_size : int
        Scenarios per batch, to bound memory at ``batch_size * n`` draws.
    z_shift : float
        Added to every factor draw. Negative values move the whole
        distribution of the economy towards bad states (see ``stress``).
    """
    pd = np.clip(np.asarray(pd_hat, dtype=float), 1e-12, 1 - 1e-12)
    n = pd.shape[0]
    lgd = _as_vector(lgd, n, "lgd")
    ead = _as_vector(ead, n, "ead")
    rho = (
        asset_correlation(pd, asset_class) if rho is None else _as_vector(rho, n, "rho")
    )
    loss_given_default = lgd * ead
    rng = np.random.default_rng(seed)
    losses = np.empty(n_sims)
    for start in range(0, n_sims, batch_size):
        b = min(batch_size, n_sims - start)
        z = rng.standard_normal(b) + z_shift
        p_z = conditional_pd(pd[None, :], rho[None, :], z[:, None])
        defaults = rng.uniform(size=(b, n)) < p_z
        losses[start : start + b] = defaults @ loss_given_default
    return losses


def granular_quantile(
    pd_hat, lgd=0.45, ead=1.0, rho=None, asset_class="other_retail", q=0.999
) -> float:
    """Loss quantile of an infinitely granular portfolio (Gordy, 2003)."""
    pd = np.asarray(pd_hat, dtype=float)
    n = pd.shape[0]
    rho = (
        asset_correlation(pd, asset_class) if rho is None else _as_vector(rho, n, "rho")
    )
    p_q = conditional_pd(pd, rho, norm.ppf(1 - q))
    return float(np.sum(_as_vector(lgd, n, "lgd") * _as_vector(ead, n, "ead") * p_q))


@dataclass(frozen=True)
class RiskMeasures:
    expected_loss: float
    std: float
    var: dict[float, float]
    es: dict[float, float]

    def unexpected_loss(self, q: float) -> float:
        """VaR at level ``q`` in excess of expected loss."""
        return self.var[q] - self.expected_loss


def risk_measures(losses, levels=(0.99, 0.999)) -> RiskMeasures:
    """Expected loss, standard deviation, VaR and expected shortfall.

    VaR is the empirical ``q``-quantile and expected shortfall the mean of
    losses at or above it.
    """
    x = np.sort(np.asarray(losses, dtype=float))
    var, es = {}, {}
    for q in levels:
        k = int(np.ceil(q * len(x))) - 1
        var[q] = float(x[k])
        es[q] = float(x[k:].mean())
    return RiskMeasures(float(x.mean()), float(x.std(ddof=1)), var, es)


def quantile_interval(losses, q: float, level: float = 0.95) -> tuple[float, float]:
    """Distribution-free confidence interval for the ``q``-quantile.

    Uses order statistics: the number of simulated losses below the true
    quantile is binomial with parameters ``n`` and ``q``.
    """
    x = np.sort(np.asarray(losses, dtype=float))
    n = len(x)
    a = (1 - level) / 2
    lo = int(binom.ppf(a, n, q))
    hi = int(binom.ppf(1 - a, n, q))
    return float(x[max(lo - 1, 0)]), float(x[min(hi, n - 1)])
