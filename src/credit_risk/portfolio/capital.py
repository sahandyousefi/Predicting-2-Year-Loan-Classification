"""Basel IRB capital requirement under the asymptotic single risk factor model.

In the ASRF model (Vasicek, 2002; Gordy, 2003) obligor ``i`` defaults when
its asset value :math:`\\sqrt{R}\\,Z + \\sqrt{1-R}\\,\\varepsilon_i` falls
below :math:`\\Phi^{-1}(\\mathrm{PD}_i)`, where :math:`Z` is a systematic
factor shared by all obligors. In an infinitely granular portfolio the loss
conditional on :math:`Z` is deterministic, and the IRB capital charge per
unit of exposure is the conditional expected loss at the 99.9% quantile of
:math:`Z` less the unconditional expected loss:

.. math::

    K = \\mathrm{LGD}\\left[\\Phi\\!\\left(
        \\frac{\\Phi^{-1}(\\mathrm{PD}) + \\sqrt{R}\\,\\Phi^{-1}(0.999)}
        {\\sqrt{1-R}}\\right) - \\mathrm{PD}\\right] \\cdot \\mathrm{MA}.

The asset correlation ``R`` and the maturity adjustment ``MA`` follow the
supervisory formulas of the Basel II framework (BCBS, 2006). Risk-weighted
assets are ``12.5 * K * EAD``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

CONFIDENCE = 0.999
BASEL_II_PD_FLOOR = 0.0003
ASSET_CLASSES = ("corporate", "mortgage", "revolving", "other_retail")


def _exp_weight(pd: np.ndarray, k: float) -> np.ndarray:
    return (1 - np.exp(-k * pd)) / (1 - np.exp(-k))


def asset_correlation(pd_hat, asset_class: str = "other_retail") -> np.ndarray:
    """Supervisory asset correlation ``R`` for an IRB asset class."""
    pd = np.asarray(pd_hat, dtype=float)
    if asset_class == "corporate":
        w = _exp_weight(pd, 50.0)
        return 0.12 * w + 0.24 * (1 - w)
    if asset_class == "other_retail":
        w = _exp_weight(pd, 35.0)
        return 0.03 * w + 0.16 * (1 - w)
    if asset_class == "mortgage":
        return np.full_like(pd, 0.15)
    if asset_class == "revolving":
        return np.full_like(pd, 0.04)
    raise ValueError(f"asset_class must be one of {ASSET_CLASSES}")


def maturity_adjustment(pd_hat, maturity: float = 2.5) -> np.ndarray:
    """Corporate maturity adjustment; equal to one for ``maturity = 1``."""
    pd = np.asarray(pd_hat, dtype=float)
    b = (0.11852 - 0.05478 * np.log(pd)) ** 2
    return (1 + (maturity - 2.5) * b) / (1 - 1.5 * b)


def conditional_pd(pd_hat, rho, z) -> np.ndarray:
    """PD conditional on the systematic factor taking the value ``z``.

    Low values of ``z`` are bad states of the economy.
    """
    pd = np.asarray(pd_hat, dtype=float)
    rho = np.asarray(rho, dtype=float)
    return norm.cdf((norm.ppf(pd) - np.sqrt(rho) * z) / np.sqrt(1 - rho))


def capital_requirement(
    pd_hat,
    lgd=0.45,
    asset_class: str = "other_retail",
    maturity: float = 2.5,
    pd_floor: float = BASEL_II_PD_FLOOR,
    confidence: float = CONFIDENCE,
) -> np.ndarray:
    """IRB capital requirement ``K`` per unit of EAD.

    PDs are floored at ``pd_floor``. Defaulted exposures (PD of one) get
    ``K = 0`` from the formula; in practice they are covered by specific
    provisions and a separate best-estimate charge, which is out of scope.
    """
    pd = np.clip(np.asarray(pd_hat, dtype=float), pd_floor, 1.0)
    lgd = np.asarray(lgd, dtype=float)
    rho = asset_correlation(pd, asset_class)
    # Conditional PD in the 1 - confidence worst state of the factor.
    k = lgd * (conditional_pd(pd, rho, norm.ppf(1 - confidence)) - pd)
    if asset_class == "corporate":
        k = k * maturity_adjustment(pd, maturity)
    return np.where(pd >= 1.0, 0.0, k)


@dataclass(frozen=True)
class CapitalSummary:
    ead: float
    expected_loss: float
    capital: float
    rwa: float

    @property
    def risk_weight(self) -> float:
        """Exposure-weighted average risk weight."""
        return self.rwa / self.ead

    @property
    def capital_ratio(self) -> float:
        """Capital requirement as a share of EAD."""
        return self.capital / self.ead


def capital_table(
    pd_hat,
    lgd=0.45,
    ead=1.0,
    asset_class: str = "other_retail",
    maturity: float = 2.5,
    pd_floor: float = BASEL_II_PD_FLOOR,
) -> pd.DataFrame:
    """Per-exposure PD, correlation, expected loss, capital and RWA."""
    pd_raw = np.asarray(pd_hat, dtype=float)
    n = pd_raw.shape[0]
    lgd = np.broadcast_to(np.asarray(lgd, dtype=float), (n,))
    ead = np.broadcast_to(np.asarray(ead, dtype=float), (n,))
    pd_used = np.clip(pd_raw, pd_floor, 1.0)
    k = capital_requirement(pd_used, lgd, asset_class, maturity, pd_floor)
    return pd.DataFrame(
        {
            "pd": pd_used,
            "lgd": lgd,
            "ead": ead,
            "correlation": asset_correlation(pd_used, asset_class),
            "expected_loss": pd_used * lgd * ead,
            "k": k,
            "capital": k * ead,
            "rwa": 12.5 * k * ead,
        }
    )


def summarize_capital(table: pd.DataFrame) -> CapitalSummary:
    """Portfolio totals of a :func:`capital_table`."""
    return CapitalSummary(
        ead=float(table["ead"].sum()),
        expected_loss=float(table["expected_loss"].sum()),
        capital=float(table["capital"].sum()),
        rwa=float(table["rwa"].sum()),
    )
