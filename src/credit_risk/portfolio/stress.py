"""Macroeconomic stress testing through a shift of the systematic factor.

If the factor :math:`Z` in the one-factor model is drawn from
:math:`N(\\mu, 1)` instead of :math:`N(0, 1)`, the unconditional PD of an
obligor with correlation :math:`R` becomes

.. math::

    \\mathrm{PD}_\\mu = \\Phi(\\Phi^{-1}(\\mathrm{PD}) - \\sqrt{R}\\,\\mu),

because :math:`\\sqrt{R}(Z - \\mu) + \\sqrt{1-R}\\,\\varepsilon` is standard
normal. A scenario is a value of :math:`\\mu` (negative is adverse) and an
LGD multiplier for downturn recoveries. :math:`\\mu` can be set directly or
solved from a target portfolio default rate, for example one produced by a
satellite model that links default rates to unemployment and GDP.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from credit_risk.portfolio.capital import (
    BASEL_II_PD_FLOOR,
    asset_correlation,
    capital_requirement,
)
from credit_risk.portfolio.master_scale import MasterScale


@dataclass(frozen=True)
class Scenario:
    name: str
    factor_shift: float = 0.0
    lgd_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if self.lgd_multiplier <= 0:
            raise ValueError("lgd_multiplier must be positive")


# Illustrative scenarios; a production exercise takes them from a
# macroeconomic satellite model.
DEFAULT_SCENARIOS = (
    Scenario("baseline", 0.0, 1.0),
    Scenario("adverse", -1.0, 1.1),
    Scenario("severely_adverse", -2.0, 1.2),
)


def stressed_pd(pd_hat, factor_shift: float, rho=None, asset_class="other_retail"):
    """Unconditional PD when the factor mean moves to ``factor_shift``."""
    pd = np.clip(np.asarray(pd_hat, dtype=float), 1e-12, 1 - 1e-12)
    rho = asset_correlation(pd, asset_class) if rho is None else np.asarray(rho)
    return norm.cdf(norm.ppf(pd) - np.sqrt(rho) * factor_shift)


def shift_for_default_rate(
    pd_hat, target_rate: float, rho=None, asset_class="other_retail", weights=None
) -> float:
    """Factor shift at which the weighted mean stressed PD equals ``target_rate``."""
    if not 0 < target_rate < 1:
        raise ValueError("target_rate must be in (0, 1)")

    def gap(mu: float) -> float:
        p = stressed_pd(pd_hat, mu, rho, asset_class)
        return float(np.average(p, weights=weights)) - target_rate

    return float(brentq(gap, -10.0, 10.0))


def run_stress(
    pd_hat,
    lgd=0.45,
    ead=1.0,
    scenarios: Sequence[Scenario] = DEFAULT_SCENARIOS,
    asset_class: str = "other_retail",
    pd_floor: float = BASEL_II_PD_FLOOR,
) -> pd.DataFrame:
    """Default rate, expected loss and IRB capital under each scenario.

    Capital is recomputed with the stressed PD and LGD, so the table shows
    both the loss the scenario produces and the capital the IRB formula would
    require at the end of it. Changes are relative to the first scenario.
    """
    pd0 = np.asarray(pd_hat, dtype=float)
    n = pd0.shape[0]
    lgd0 = np.broadcast_to(np.asarray(lgd, dtype=float), (n,))
    ead = np.broadcast_to(np.asarray(ead, dtype=float), (n,))
    rho = asset_correlation(np.clip(pd0, pd_floor, 1.0), asset_class)
    total_ead = ead.sum()
    rows = []
    for sc in scenarios:
        p = stressed_pd(pd0, sc.factor_shift, rho)
        lgd_s = np.minimum(lgd0 * sc.lgd_multiplier, 1.0)
        k = capital_requirement(p, lgd_s, asset_class, pd_floor=pd_floor)
        el = float(np.sum(p * lgd_s * ead))
        rows.append(
            {
                "scenario": sc.name,
                "factor_shift": sc.factor_shift,
                "lgd_multiplier": sc.lgd_multiplier,
                "default_rate": float(np.average(p, weights=ead)),
                "expected_loss": el,
                "loss_rate": el / total_ead,
                "capital": float(np.sum(k * ead)),
                "rwa": float(12.5 * np.sum(k * ead)),
            }
        )
    out = pd.DataFrame(rows)
    for col in ("default_rate", "expected_loss", "capital"):
        out[f"{col}_change"] = out[col] / out[col].iloc[0] - 1
    return out


def grade_migration(pd_before, pd_after, scale: MasterScale) -> pd.DataFrame:
    """Share of accounts moving from each grade to each grade (row-normalized)."""
    before = pd.Categorical(scale.grade(pd_before), categories=scale.labels)
    after = pd.Categorical(scale.grade(pd_after), categories=scale.labels)
    table = pd.crosstab(before, after, normalize="index", dropna=False)
    table.index.name, table.columns.name = "from", "to"
    return table.reindex(index=scale.labels, columns=scale.labels, fill_value=0.0)
