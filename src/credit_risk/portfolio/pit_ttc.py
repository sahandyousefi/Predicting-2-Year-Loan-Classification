"""Point-in-time and through-the-cycle PD calibration.

A through-the-cycle (TTC) PD is calibrated to the long-run average default
rate and moves only when the borrower changes. A point-in-time (PIT) PD also
moves with the economy. In the one-factor model the two are linked by the
conditional PD, :math:`\\mathrm{PD}^{\\mathrm{PIT}}_t =
\\mathrm{PD}^{\\mathrm{TTC}}(z_t)`, so a TTC model and an estimate of the
current factor give a PIT PD. Capital models usually want TTC PDs, which
keep capital from swinging with the cycle; IFRS 9 and CECL provisions and
pricing want PIT PDs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm

from credit_risk.portfolio.capital import conditional_pd

_EPS = 1e-6


def vintage_default_rates(y_true, vintage) -> pd.DataFrame:
    """Count, defaults and default rate per vintage, in time order."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=int), "vintage": vintage})
    g = df.groupby("vintage", sort=True)["y"]
    return pd.DataFrame({"n": g.size(), "defaults": g.sum(), "default_rate": g.mean()})


def calibrate_to_rate(pd_hat, rate: float) -> np.ndarray:
    """Shift log-odds so that the mean PD equals ``rate`` exactly."""
    if not 0 < rate < 1:
        raise ValueError("rate must be in (0, 1)")
    lo = logit(np.clip(np.asarray(pd_hat, dtype=float), _EPS, 1 - _EPS))
    shift = brentq(lambda c: expit(lo + c).mean() - rate, -30, 30)
    return expit(lo + shift)


def to_ttc(pd_hat, y_true, vintage) -> np.ndarray:
    """TTC PD: model PDs recentred on the long-run average default rate.

    The long-run average is the unweighted mean of vintage default rates, so
    that every period of the cycle counts equally regardless of volume.
    """
    lrdr = float(vintage_default_rates(y_true, vintage)["default_rate"].mean())
    return calibrate_to_rate(pd_hat, lrdr)


def implied_factor(pd_ttc, y_true, vintage, rho: float) -> pd.Series:
    """Factor value per vintage at which the mean PIT PD equals the default rate."""
    p = np.asarray(pd_ttc, dtype=float)
    v = pd.Series(np.asarray(vintage))
    rates = vintage_default_rates(y_true, vintage)
    z = {}
    for key, row in rates.iterrows():
        mask = (v == key).to_numpy()
        n = row["n"]
        # Keep the target inside (0, 1) for vintages with no or only defaults.
        dr = float(np.clip(row["default_rate"], 0.5 / n, 1 - 0.5 / n))
        z[key] = brentq(
            lambda s, m=mask, d=dr: conditional_pd(p[m], rho, s).mean() - d, -10, 10
        )
    return pd.Series(z, name="factor")


def estimate_asset_correlation(default_rates, n_obligors=None) -> float:
    """Method-of-moments asset correlation from a default rate series.

    In a large homogeneous portfolio :math:`\\Phi^{-1}(\\mathrm{DR}_t)` has
    variance :math:`R / (1 - R)`. With finite vintages the binomial sampling
    variance of each rate, mapped through the delta method, is subtracted.
    """
    dr = np.clip(np.asarray(default_rates, dtype=float), _EPS, 1 - _EPS)
    x = norm.ppf(dr)
    v = float(np.var(x, ddof=1))
    if n_obligors is not None:
        n = np.broadcast_to(np.asarray(n_obligors, dtype=float), dr.shape)
        v -= float(np.mean(dr * (1 - dr) / (n * norm.pdf(x) ** 2)))
    v = max(v, 0.0)
    return v / (1 + v)


def pit_from_ttc(pd_ttc, factor, rho: float) -> np.ndarray:
    """PIT PD from a TTC PD and a factor value per row."""
    return conditional_pd(pd_ttc, rho, np.asarray(factor, dtype=float))


def cycle_backtest(pd_ttc, y_true, vintage, rho: float, lag: int = 1) -> pd.DataFrame:
    """Default rate against mean TTC and PIT PD per vintage.

    The PIT PD of vintage ``t`` uses the factor implied by vintage
    ``t - lag``, since the current factor is not known when the PD is
    assigned. Vintages before the first available estimate use ``z = 0``.
    """
    p = np.asarray(pd_ttc, dtype=float)
    v = pd.Series(np.asarray(vintage))
    out = vintage_default_rates(y_true, vintage)
    z = implied_factor(p, y_true, vintage, rho)
    z_used = z.shift(lag).fillna(0.0)
    mean_ttc, mean_pit = [], []
    for key in out.index:
        mask = (v == key).to_numpy()
        mean_ttc.append(p[mask].mean())
        mean_pit.append(pit_from_ttc(p[mask], z_used[key], rho).mean())
    out["implied_factor"] = z
    out["mean_pd_ttc"] = mean_ttc
    out["mean_pd_pit"] = mean_pit
    out["error_ttc"] = out["mean_pd_ttc"] - out["default_rate"]
    out["error_pit"] = out["mean_pd_pit"] - out["default_rate"]
    return out
