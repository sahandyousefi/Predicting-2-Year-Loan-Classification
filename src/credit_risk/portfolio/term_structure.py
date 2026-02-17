"""PD term structure from a discrete-time hazard model.

For an account with monthly hazard :math:`h_t`, the survival function is
:math:`S_t = \\prod_{s \\le t} (1 - h_s)` and three related curves describe
the timing of default:

.. math::

    F_t = 1 - S_t, \\qquad
    m_t = S_{t-1} h_t = F_t - F_{t-1}, \\qquad
    \\mathrm{PD}_{a,b} = \\frac{F_b - F_a}{1 - F_a},

the cumulative PD, the marginal (unconditional) PD of default in month
:math:`t`, and the forward PD of default in :math:`(a, b]` given survival to
:math:`a`. The 12-month PD is :math:`F_{\\min(12, M)}` and the lifetime PD is
:math:`F_M` for remaining maturity :math:`M`, which is what IFRS 9 staging and
lifetime expected credit loss need (IASB, 2014).

A hazard model fitted on a window of :math:`T` months cannot see beyond it.
Longer maturities use flat extrapolation: the hazard of the last fitted month
is held constant, which is the usual default when no longer history exists and
should be revisited once seasoned vintages are available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from credit_risk.models.survival import kaplan_meier


class HazardModel(Protocol):
    def hazard(self, X) -> np.ndarray: ...


def _horizon_index(horizon, n: int, max_months: int) -> np.ndarray:
    h = np.broadcast_to(np.asarray(horizon, dtype=int), (n,))
    if np.any(h < 0) or np.any(h > max_months):
        raise ValueError(f"horizons must be between 0 and {max_months}")
    return h


@dataclass(frozen=True)
class PDTermStructure:
    """Monthly hazard of each account and the curves derived from it.

    Attributes
    ----------
    hazard : ndarray
        Monthly hazard, shape ``(n, max_months)``; column ``t - 1`` is month t.
    extrapolated_from : int
        Last month estimated by the model; later months are extrapolated.
    """

    hazard: np.ndarray
    extrapolated_from: int

    @property
    def max_months(self) -> int:
        return self.hazard.shape[1]

    @property
    def survival(self) -> np.ndarray:
        """:math:`S_t` for months 1 to ``max_months``."""
        return np.cumprod(1.0 - self.hazard, axis=1)

    @property
    def cumulative(self) -> np.ndarray:
        """Cumulative PD :math:`F_t`."""
        return 1.0 - self.survival

    @property
    def marginal(self) -> np.ndarray:
        """Unconditional probability of default in each month, :math:`m_t`."""
        s = self.survival
        prev = np.hstack([np.ones((s.shape[0], 1)), s[:, :-1]])
        return prev * self.hazard

    def cumulative_at(self, horizon) -> np.ndarray:
        """:math:`F_h` per account; ``horizon`` is a scalar or one per account.

        A horizon of zero gives a PD of zero.
        """
        f = np.hstack([np.zeros((self.hazard.shape[0], 1)), self.cumulative])
        h = _horizon_index(horizon, f.shape[0], self.max_months)
        return f[np.arange(f.shape[0]), h]

    def forward_pd(self, start, length: int = 12) -> np.ndarray:
        """PD in ``(start, start + length]`` given survival to ``start``."""
        start_arr = np.asarray(start, dtype=int)
        f_a = self.cumulative_at(start_arr)
        end = np.minimum(start_arr + length, self.max_months)
        f_b = self.cumulative_at(end)
        return (f_b - f_a) / np.maximum(1.0 - f_a, 1e-12)

    def twelve_month(self, remaining_term=12) -> np.ndarray:
        """12-month PD, or lifetime PD when fewer than 12 months remain."""
        return self.cumulative_at(np.minimum(np.asarray(remaining_term), 12))

    def lifetime(self, remaining_term) -> np.ndarray:
        """PD over the remaining contractual term of each account."""
        return self.cumulative_at(remaining_term)


def term_structure(
    model: HazardModel, X, max_months: int | None = None
) -> PDTermStructure:
    """Term structure of each account up to ``max_months``.

    Months after ``model.max_time`` repeat the hazard of the last fitted month.
    """
    h = np.asarray(model.hazard(X), dtype=float)
    fitted = h.shape[1]
    max_months = max_months or fitted
    if max_months < 1:
        raise ValueError("max_months must be positive")
    if max_months > fitted:
        tail = np.repeat(h[:, -1:], max_months - fitted, axis=1)
        h = np.hstack([h, tail])
    return PDTermStructure(h[:, :max_months], min(fitted, max_months))


def annual_table(ts: PDTermStructure, weights=None) -> pd.DataFrame:
    """Portfolio PD by contract year.

    Columns are the mean marginal PD of the year, the mean forward PD given
    survival to the start of the year, the mean cumulative PD at year end and
    whether any month of the year is extrapolated. Means are weighted by
    ``weights`` (for example EAD) when given.
    """
    w = None if weights is None else np.asarray(weights, dtype=float)
    years = int(np.ceil(ts.max_months / 12))
    rows = []
    for y in range(1, years + 1):
        a, b = 12 * (y - 1), min(12 * y, ts.max_months)
        f_a, f_b = ts.cumulative_at(a), ts.cumulative_at(b)
        rows.append(
            {
                "year": y,
                "months": f"{a + 1}-{b}",
                "marginal_pd": float(np.average(f_b - f_a, weights=w)),
                "forward_pd": float(np.average(ts.forward_pd(a, b - a), weights=w)),
                "cumulative_pd": float(np.average(f_b, weights=w)),
                "extrapolated": b > ts.extrapolated_from,
            }
        )
    return pd.DataFrame(rows)


def backtest_against_km(
    ts: PDTermStructure, duration, event, months=(6, 12, 18, 24, 36)
) -> pd.DataFrame:
    """Mean predicted cumulative PD against the Kaplan-Meier estimate.

    Kaplan-Meier pools all accounts and handles censoring without covariates,
    so agreement of the mean curve is a check of the level of the term
    structure, not of the ranking.
    """
    months = [m for m in months if m <= min(ts.extrapolated_from, ts.max_months)]
    km = 1.0 - kaplan_meier(duration, event, max(months))
    return pd.DataFrame(
        {
            "month": months,
            "predicted": [float(ts.cumulative_at(m).mean()) for m in months],
            "kaplan_meier": [float(km[m - 1]) for m in months],
        }
    )
