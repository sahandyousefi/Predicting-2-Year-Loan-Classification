"""Long-run average default rate and margin of conservatism.

IRB PDs are calibrated to the long-run average of one-year default rates,
taken as the arithmetic mean of the yearly rates so that every year of the
cycle counts equally (EBA, 2017). The estimate rests on a
short, autocorrelated series, so a margin of conservatism (MoC) is added for
three categories of uncertainty: data deficiencies (A), methodological
deficiencies (B) and general estimation error (C) (EBA, 2017).

Category C is quantified here as the distance from the estimate to a one-sided
upper confidence bound. Yearly default rates follow the credit cycle, so they
are positively autocorrelated and an interval that treats them as independent
is too narrow. With lag-one autocorrelation :math:`r_1`, the variance of the
mean is inflated by :math:`(1 + r_1)/(1 - r_1)` (an AR(1) approximation),
equivalently the effective number of years is
:math:`T_{\\mathrm{eff}} = T(1 - r_1)/(1 + r_1)`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from credit_risk.data.cycle import factor_path
from credit_risk.portfolio.capital import (
    capital_table,
    conditional_pd,
    summarize_capital,
)
from credit_risk.portfolio.pit_ttc import calibrate_to_rate


def lag1_autocorrelation(x) -> float:
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    denom = float((d**2).sum())
    return float((d[1:] * d[:-1]).sum() / denom) if denom > 0 else 0.0


def effective_years(default_rates) -> float:
    """Number of independent years carrying the same information as the series.

    The autocorrelation is floored at zero, so negative values never shrink
    the interval, and capped at 0.9 to keep the estimate finite.
    """
    r = float(np.clip(lag1_autocorrelation(default_rates), 0.0, 0.9))
    return len(np.asarray(default_rates)) * (1 - r) / (1 + r)


@dataclass(frozen=True)
class LongRunEstimate:
    """Long-run average default rate with its upper bound.

    Attributes
    ----------
    arithmetic : float
        Mean of yearly default rates.
    pooled : float or None
        Total defaults over total obligors, when counts are given.
    upper : float
        One-sided upper confidence bound of the arithmetic mean.
    years : int
        Length of the series.
    effective_years : float
        Years after the autocorrelation adjustment.
    confidence : float
        Confidence level of ``upper``.
    """

    arithmetic: float
    pooled: float | None
    upper: float
    years: int
    effective_years: float
    confidence: float

    @property
    def moc_c(self) -> float:
        """Margin for general estimation error, ``upper - arithmetic``."""
        return self.upper - self.arithmetic


def long_run_default_rate(
    default_rates,
    obligors=None,
    confidence: float = 0.9,
    adjust_autocorrelation: bool = True,
) -> LongRunEstimate:
    """Arithmetic long-run average default rate and its upper bound.

    The bound is the one-sided Student t bound with ``T_eff - 1`` degrees of
    freedom and standard error ``s / sqrt(T_eff)``.
    """
    dr = np.asarray(default_rates, dtype=float)
    if len(dr) < 3:
        raise ValueError("at least three years of default rates are required")
    if not 0.5 <= confidence < 1:
        raise ValueError("confidence must be in [0.5, 1)")
    mean = float(dr.mean())
    t_eff = effective_years(dr) if adjust_autocorrelation else float(len(dr))
    t_eff = max(t_eff, 2.0)
    se = float(dr.std(ddof=1)) / np.sqrt(t_eff)
    upper = mean + float(student_t.ppf(confidence, t_eff - 1)) * se
    pooled = None
    if obligors is not None:
        n = np.broadcast_to(np.asarray(obligors, dtype=float), dr.shape)
        pooled = float((dr * n).sum() / n.sum())
    return LongRunEstimate(
        mean, pooled, float(min(upper, 1.0)), len(dr), t_eff, confidence
    )


@dataclass(frozen=True)
class MarginOfConservatism:
    """Additive margins on the long-run default rate, by EBA category.

    ``a`` and ``b`` are set by the modeller from identified deficiencies,
    for example a window that misses a downturn or a change in the default
    definition; ``c`` comes from :class:`LongRunEstimate`.
    """

    a: float = 0.0
    b: float = 0.0
    c: float = 0.0

    @property
    def total(self) -> float:
        return self.a + self.b + self.c


def simulate_default_rates(
    n_years: int,
    obligors: int = 5000,
    long_run_pd: float = 0.03,
    rho: float = 0.08,
    period: float = 8.0,
    growth: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Yearly default rates of a homogeneous portfolio over a credit cycle.

    The portfolio starts with ``obligors`` accounts and grows by ``growth``
    per year. Returns the number of obligors, the factor, the expected default
    rate given the factor and the observed rate. The mean of
    ``expected_rate`` over a long path is the true long-run rate.
    """
    z = factor_path(n_years, period=period, seed=seed)
    expected = conditional_pd(long_run_pd, rho, z)
    n = np.round(obligors * (1 + growth) ** np.arange(n_years)).astype(int)
    rng = np.random.default_rng([seed, 606])
    observed = rng.binomial(n, expected) / n
    return pd.DataFrame(
        {
            "obligors": n,
            "factor": z,
            "expected_rate": expected,
            "default_rate": observed,
        }
    )


def window_study(
    default_rates,
    true_rate: float,
    windows=(5, 10, 20),
    confidence: float = 0.9,
) -> pd.DataFrame:
    """Bias, spread and coverage of the long-run estimate by window length.

    Every contiguous window of each length is treated as an observation
    period. Coverage is the share of windows whose upper bound is at least
    ``true_rate``; a correct bound has coverage near ``confidence``.
    """
    dr = np.asarray(default_rates, dtype=float)
    rows = []
    for w in windows:
        starts = range(0, len(dr) - w + 1)
        est = [long_run_default_rate(dr[s : s + w], None, confidence) for s in starts]
        naive = [
            long_run_default_rate(dr[s : s + w], None, confidence, False)
            for s in starts
        ]
        mean = np.array([e.arithmetic for e in est])
        rows.append(
            {
                "window_years": w,
                "windows": len(est),
                "bias": float(mean.mean() - true_rate),
                "sd": float(mean.std(ddof=1)),
                "mean_moc_c": float(np.mean([e.moc_c for e in est])),
                "coverage_adjusted": float(
                    np.mean([e.upper >= true_rate for e in est])
                ),
                "coverage_naive": float(np.mean([e.upper >= true_rate for e in naive])),
            }
        )
    return pd.DataFrame(rows)


def calibration_capital_effect(
    pd_model,
    targets: dict[str, float],
    lgd: float = 0.45,
    ead=1.0,
    asset_class: str = "other_retail",
) -> pd.DataFrame:
    """Mean PD, capital and RWA after calibrating to each target rate.

    The first target is the reference for the relative change in capital.
    """
    rows = []
    for name, rate in targets.items():
        p = calibrate_to_rate(pd_model, rate)
        s = summarize_capital(capital_table(p, lgd, ead, asset_class))
        rows.append(
            {
                "calibration": name,
                "target_rate": rate,
                "mean_pd": float(p.mean()),
                "expected_loss": s.expected_loss,
                "capital": s.capital,
                "rwa": s.rwa,
                "risk_weight": s.risk_weight,
            }
        )
    out = pd.DataFrame(rows)
    # Adding zero turns a negative zero into zero for display.
    out["capital_change"] = (out["capital"] / out["capital"].iloc[0] - 1) + 0.0
    return out
