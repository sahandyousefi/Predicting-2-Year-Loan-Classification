"""Synthetic vintages with a cyclical default rate.

Each vintage shares one value of the systematic factor ``z_t`` of the
one-factor model. The factor follows a sine wave plus noise, scaled to unit
variance, so default rates rise and fall over a credit cycle. Every borrower
has a known through-the-cycle PD, from a logistic function of a risk score,
and a known point-in-time PD, the PD conditional on the factor of the
vintage. Outcomes are drawn from the point-in-time PD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from credit_risk.data.vintage import VINTAGE_COLUMN
from credit_risk.portfolio.capital import conditional_pd

TARGET = "dlq_2yrs"


def factor_path(
    n_vintages: int,
    amplitude: float = 1.5,
    period: float = 20.0,
    noise_sd: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Cyclical factor path with unit variance in expectation."""
    rng = np.random.default_rng([seed, 1])
    t = np.arange(n_vintages)
    raw = amplitude * np.sin(2 * np.pi * t / period) + noise_sd * rng.normal(
        size=n_vintages
    )
    return raw / np.sqrt(amplitude**2 / 2 + noise_sd**2)


def make_cyclical_portfolio(
    n_per_vintage: int = 1000,
    n_vintages: int = 40,
    base_rate: float = 0.05,
    slope: float = 1.2,
    rho: float = 0.08,
    amplitude: float = 1.5,
    period: float = 20.0,
    noise_sd: float = 0.5,
    start: str = "2014-01",
    freq: str = "Q",
    seed: int = 0,
) -> pd.DataFrame:
    """Borrowers by vintage with known TTC and PIT PDs.

    Returns columns ``vintage``, ``score`` (standard normal risk score),
    ``pd_ttc``, ``factor``, ``pd_pit`` and ``dlq_2yrs``. The intercept is set
    so that the mean TTC PD equals ``base_rate``.
    """
    rng = np.random.default_rng([seed, 0])
    n = n_per_vintage * n_vintages
    score = rng.standard_normal(n)
    intercept = brentq(lambda b: expit(b + slope * score).mean() - base_rate, -20, 20)
    pd_ttc = expit(intercept + slope * score)
    z = factor_path(n_vintages, amplitude, period, noise_sd, seed)
    t = np.repeat(np.arange(n_vintages), n_per_vintage)
    pd_pit = conditional_pd(pd_ttc, rho, z[t])
    y = (rng.uniform(size=n) < pd_pit).astype(int)
    periods = pd.period_range(start, periods=n_vintages, freq=freq)
    return pd.DataFrame(
        {
            VINTAGE_COLUMN: periods[t],
            "score": score,
            "pd_ttc": pd_ttc,
            "factor": z[t],
            "pd_pit": pd_pit,
            TARGET: y,
        }
    )
