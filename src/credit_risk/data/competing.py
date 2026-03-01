"""Synthetic loan histories in which a loan ends by default or by prepayment.

:mod:`credit_risk.data.survival` treats every exit without default as
censoring that is unrelated to risk. Real loans also end because the borrower
repays early or refinances, which good borrowers do more often, and a loan that
was repaid can no longer default. This module simulates both exits from known
monthly hazards

.. math::

    h_D(t \\mid x, u) &= \\operatorname{expit}\\{\\alpha_D + \\log b(t)
        + \\eta(x) + \\sigma u\\}, \\\\
    h_P(t \\mid x, u) &= \\operatorname{expit}\\{\\alpha_P + \\log r(t)
        - \\gamma\\,\\eta(x) - \\sigma u\\},

with the hump-shaped default baseline :math:`b` and risk index :math:`\\eta` of
the survival simulator, and a prepayment ramp :math:`r(t) = \\min(t / 12, 1)`.
:math:`\\gamma` makes prepayment depend on measured risk. The factor
:math:`u \\sim N(0, 1)` stands for information that is not in the data and acts
on both exits in opposite directions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from credit_risk.data.schema import FEATURES
from credit_risk.data.survival import DURATION, baseline_shape, risk_index
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic

CAUSE = "cause"
ACTIVE, DEFAULT, PREPAID = 0, 1, 2
RAMP_MONTHS = 12
_COMPETING_STREAM = 727


@dataclass(frozen=True)
class CompetingSpec:
    """Parameters of the simulated histories.

    Attributes
    ----------
    n : int
        Number of loans.
    max_months : int
        Length of the observation window.
    pd_24 : float
        Mean probability of default within 24 months if no loan were prepaid.
    peak_month : float
        Month at which the default baseline peaks.
    prepay_24 : float
        Mean probability of prepayment within 24 months if no loan defaulted;
        zero switches prepayment off.
    risk_link : float
        Strength :math:`\\gamma` with which low-risk loans prepay more often.
    hidden : float
        Standard deviation :math:`\\sigma` of the factor absent from the data.
    seed : int
        Random seed.
    """

    n: int = 20000
    max_months: int = 36
    pd_24: float = 0.15
    peak_month: float = 12.0
    prepay_24: float = 0.4
    risk_link: float = 0.5
    hidden: float = 0.0
    seed: int = 0


@dataclass
class CompetingSample:
    """Simulated loans and the hazards that generated them.

    ``frame`` holds the benchmark attributes, ``duration`` (last month
    observed) and ``cause`` (0 still active at the end of the window, 1
    default, 2 prepaid). The hazards are ``(n, max_months)`` arrays.
    """

    frame: pd.DataFrame
    default_hazard: np.ndarray
    prepay_hazard: np.ndarray

    def true_incidence(self) -> np.ndarray:
        """Probability of default by each month when loans can be prepaid."""
        active = np.cumprod(1.0 - self.default_hazard - self.prepay_hazard, axis=1)
        before = np.hstack([np.ones((len(active), 1)), active[:, :-1]])
        return np.cumsum(before * self.default_hazard, axis=1)

    def true_net_pd(self) -> np.ndarray:
        """Probability of default in the window if no loan could be prepaid."""
        return 1.0 - np.prod(1.0 - self.default_hazard, axis=1)


def _solve_level(shape: np.ndarray, target: float) -> np.ndarray:
    """Hazard with the given log-odds shape and mean 24-month probability."""

    def excess(level: float) -> float:
        h = expit(level + shape[:, :24])
        return float(1.0 - np.prod(1.0 - h, axis=1).mean()) - target

    return expit(brentq(excess, -25, 10) + shape)


def simulate_competing(spec: CompetingSpec | None = None) -> CompetingSample:
    """Simulate loans that end by default, by prepayment or with the window."""
    spec = spec or CompetingSpec()
    if spec.max_months < 24:
        raise ValueError("max_months must be at least 24")
    if not 0 <= spec.prepay_24 < 1:
        raise ValueError("prepay_24 must be at least 0 and below 1")
    attrs = make_synthetic(SyntheticSpec(n=spec.n, seed=spec.seed))[FEATURES]
    rng = np.random.default_rng([spec.seed, _COMPETING_STREAM])
    eta = risk_index(attrs)
    shared = spec.hidden * rng.normal(size=spec.n)
    months = np.arange(1, spec.max_months + 1)

    log_b = np.log(baseline_shape(spec.max_months, spec.peak_month))
    h_d = _solve_level(log_b[None, :] + (eta + shared)[:, None], spec.pd_24)
    if spec.prepay_24 > 0:
        ramp = np.log(np.minimum(months / RAMP_MONTHS, 1.0))
        pull = -spec.risk_link * eta - shared
        h_p = _solve_level(ramp[None, :] + pull[:, None], spec.prepay_24)
        # Both exits share one draw per month, so their hazards must not add
        # up to more than one. This binds only for extreme attribute values.
        h_p = np.minimum(h_p, 1.0 - h_d)
    else:
        h_p = np.zeros_like(h_d)

    u = rng.uniform(size=h_d.shape)
    exit_now = u < h_d + h_p
    ended = exit_now.any(axis=1)
    month = np.where(ended, exit_now.argmax(axis=1) + 1, spec.max_months)
    at_exit = (np.arange(spec.n), month - 1)
    defaulted = u[at_exit] < h_d[at_exit]
    frame = attrs.reset_index(drop=True).copy()
    frame[DURATION] = month
    frame[CAUSE] = np.where(ended, np.where(defaulted, DEFAULT, PREPAID), ACTIVE)
    return CompetingSample(frame, h_d, h_p)
