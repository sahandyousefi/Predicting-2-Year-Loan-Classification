"""Synthetic workout outcomes of defaulted accounts.

The benchmark records defaults but no recoveries, so LGD models are developed
on simulated workouts. Each year shares one value ``z`` of the systematic
factor of the one-factor model (low values are downturns). The number of
defaults per year follows the conditional PD of a homogeneous portfolio, so
bad years contribute more defaults. A defaulted account either cures and
loses nothing, or goes to recovery and loses a Beta-distributed share of its
exposure. Both stages depend on the account and on ``z``:

.. math::

    \\Pr(\\text{cure} \\mid x, z) = \\operatorname{expit}(a_c + x^\\top b_c
        + c_c z), \\qquad
    \\mathbb{E}[L \\mid \\text{no cure}, x, z] = \\operatorname{expit}(a_l
        + x^\\top b_l - c_l z),

so cure rates fall and losses rise in a downturn, the dependence documented
by Frye (2000) and Altman et al. (2005).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from credit_risk.data.cycle import factor_path
from credit_risk.data.schema import FEATURES
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.portfolio.capital import conditional_pd

_RECOVERY_STREAM = 505

LGD_FEATURES = [
    "log_balance",
    "months_on_book",
    "rev_util",
    "log_debt_ratio",
    "log_monthly_inc",
    "real_estate",
]
CURE_WEIGHTS = np.array([-0.5, 0.3, -0.4, -0.1, 0.3, 0.2])
LOSS_WEIGHTS = np.array([0.3, -0.1, 0.3, 0.1, -0.2, -0.3])


@dataclass(frozen=True)
class RecoverySpec:
    """Parameters of the simulated workout history.

    Attributes
    ----------
    n_years : int
        Number of default cohorts.
    obligors_per_year : int
        Size of the performing portfolio each year.
    pd : float
        Long-run PD of the portfolio.
    rho : float
        Asset correlation driving the annual default rate.
    cure_rate : float
        Cure probability of an average account at ``z = 0``.
    loss_rate : float
        Mean loss given no cure of an average account at ``z = 0``.
    cure_sensitivity, loss_sensitivity : float
        Loadings ``c_c`` and ``c_l`` of the two stages on the factor.
    precision : float
        Precision of the Beta distribution of the loss given no cure.
    seed : int
        Random seed.
    """

    n_years: int = 20
    obligors_per_year: int = 4000
    pd: float = 0.04
    rho: float = 0.10
    cure_rate: float = 0.40
    loss_rate: float = 0.60
    cure_sensitivity: float = 0.4
    loss_sensitivity: float = 0.3
    precision: float = 5.0
    seed: int = 0


@dataclass
class RecoverySample:
    """Defaulted accounts and the true expected LGD components.

    ``frame`` holds ``year``, ``factor``, the LGD features, ``cured`` and
    ``lgd``. ``true_cure`` and ``true_loss`` are the expected values of the
    two stages for each account, and :meth:`true_lgd` evaluates the expected
    LGD of the same accounts at any factor value.
    """

    frame: pd.DataFrame
    spec: RecoverySpec
    _x: np.ndarray

    def components(self, z) -> tuple[np.ndarray, np.ndarray]:
        s = self.spec
        z = np.broadcast_to(np.asarray(z, dtype=float), (len(self._x),))
        cure = expit(
            _logit(s.cure_rate) + self._x @ CURE_WEIGHTS + s.cure_sensitivity * z
        )
        loss = expit(
            _logit(s.loss_rate) + self._x @ LOSS_WEIGHTS - s.loss_sensitivity * z
        )
        return cure, loss

    def true_lgd(self, z) -> np.ndarray:
        cure, loss = self.components(z)
        return (1.0 - cure) * loss


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def lgd_features(frame: pd.DataFrame) -> pd.DataFrame:
    """LGD inputs from benchmark attributes plus balance and months on book."""
    return pd.DataFrame(
        {
            "log_balance": np.log(frame["balance"]),
            "months_on_book": frame["months_on_book"].astype(float),
            "rev_util": frame["rev_util"],
            "log_debt_ratio": np.log1p(frame["debt_ratio"]),
            "log_monthly_inc": np.log1p(frame["monthly_inc"]),
            "real_estate": frame["real_estate"],
        },
        index=frame.index,
    )


def simulate_recoveries(spec: RecoverySpec | None = None) -> RecoverySample:
    spec = spec or RecoverySpec()
    rng = np.random.default_rng([spec.seed, _RECOVERY_STREAM])
    z = factor_path(spec.n_years, period=8.0, seed=spec.seed)
    rate = conditional_pd(spec.pd, spec.rho, z)
    counts = rng.binomial(spec.obligors_per_year, rate)
    n = int(counts.sum())
    year = np.repeat(np.arange(spec.n_years), counts)

    attrs = make_synthetic(SyntheticSpec(n=n, seed=spec.seed))[FEATURES]
    attrs = attrs.reset_index(drop=True)
    attrs["balance"] = np.round(rng.lognormal(8.8, 0.6, n), 2)
    attrs["months_on_book"] = rng.integers(3, 48, n)
    feats = lgd_features(attrs)
    x = ((feats - feats.mean()) / feats.std()).to_numpy()

    frame = pd.DataFrame({"year": year, "factor": z[year]})
    frame = pd.concat([frame, feats.reset_index(drop=True)], axis=1)
    sample = RecoverySample(frame, spec, x)
    cure_p, loss_mu = sample.components(z[year])
    cured = rng.uniform(size=n) < cure_p
    loss = rng.beta(loss_mu * spec.precision, (1 - loss_mu) * spec.precision)
    frame["cured"] = cured.astype(int)
    frame["lgd"] = np.where(cured, 0.0, loss)
    return sample
