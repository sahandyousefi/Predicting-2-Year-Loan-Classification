"""Default and prepayment as competing risks in discrete time.

A prepaid loan is usually entered into a PD model as censored. The hazard of
default among active loans is then estimated correctly, but
:math:`1 - \\prod_t \\{1 - h_D(t)\\}` is the probability of default in a world
without prepayment, the *net* probability. The share of loans that will default
is the cumulative incidence, or *crude* probability,

.. math::

    F_D(t \\mid x) = \\sum_{s \\le t} S(s - 1 \\mid x)\\, h_D(s \\mid x),
    \\qquad
    S(t \\mid x) = \\prod_{s \\le t} \\{1 - h_D(s \\mid x) - h_P(s \\mid x)\\},

which is never larger, since a loan that has been repaid cannot default
(Prentice et al., 1978). Both cause-specific hazards are fitted with the
person-period logistic regression of :mod:`credit_risk.models.survival`.

The monthly rate at which the incidence grows among loans that have not
defaulted, :math:`\\{F_D(t) - F_D(t-1)\\} / \\{1 - F_D(t-1)\\}`, is the
subdistribution hazard of Fine and Gray (1999) in discrete time. The model
returns it as ``hazard``, so that the term structure and expected credit loss
functions, which turn a hazard into cumulative and marginal PDs, work with the
incidence without any change.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.data.competing import (
    ACTIVE,
    CAUSE,
    DEFAULT,
    PREPAID,
    CompetingSample,
    CompetingSpec,
    simulate_competing,
)
from credit_risk.data.survival import DURATION
from credit_risk.features.engineering import FEATURE_COLUMNS, add_engineered_features
from credit_risk.models.survival import DiscreteTimeHazard
from credit_risk.portfolio.ecl import expected_credit_loss
from credit_risk.portfolio.term_structure import PDTermStructure

# 24-month prepayment probability, link to measured risk, hidden factor.
STUDY_SETTINGS = (
    (0.0, 0.0, 0.0),
    (0.4, 0.0, 0.0),
    (0.4, 0.5, 0.0),
    (0.7, 0.5, 0.0),
    (0.4, 0.5, 1.0),
)


def _before(curve: np.ndarray) -> np.ndarray:
    """Value of a survival curve at the start of each month."""
    return np.hstack([np.ones((curve.shape[0], 1)), curve[:, :-1]])


class CompetingRisksHazard:
    """Cause-specific hazards of default and prepayment.

    Parameters
    ----------
    time_bins : sequence of int
        Right edges of the baseline intervals in months, for both causes.
    C : float
        Inverse L2 penalty on the attribute coefficients.
    """

    def __init__(
        self, time_bins: Sequence[int] = (3, 6, 9, 12, 18, 24, 36), C: float = 1.0
    ) -> None:
        self.default_ = DiscreteTimeHazard(time_bins, C)
        self.prepay_ = DiscreteTimeHazard(time_bins, C)

    @property
    def max_time(self) -> int:
        return self.default_.max_time

    def fit(self, X, duration, cause) -> CompetingRisksHazard:
        """Fit each hazard with exits by the other cause leaving the risk set."""
        cause = np.asarray(cause, dtype=int)
        unknown = set(np.unique(cause)) - {ACTIVE, DEFAULT, PREPAID}
        if unknown:
            raise ValueError(f"unknown causes: {sorted(unknown)}")
        for code, name in ((DEFAULT, "default"), (PREPAID, "prepayment")):
            if not np.any(cause == code):
                raise ValueError(f"no {name} among the observed exits")
        self.default_.fit(X, duration, cause == DEFAULT)
        self.prepay_.fit(X, duration, cause == PREPAID)
        return self

    def active(self, X) -> np.ndarray:
        """Probability that a loan is still active at the end of each month."""
        leave = self.default_.hazard(X) + self.prepay_.hazard(X)
        return np.cumprod(1.0 - np.minimum(leave, 1.0), axis=1)

    def incidence(self, X) -> np.ndarray:
        """Cumulative incidence of default, shape ``(n, max_time)``."""
        return np.cumsum(_before(self.active(X)) * self.default_.hazard(X), axis=1)

    def hazard(self, X) -> np.ndarray:
        """Discrete subdistribution hazard of default."""
        return subdistribution_hazard(self.incidence(X))

    def cumulative_pd(self, X, horizon: int) -> np.ndarray:
        """Probability that a loan defaults by month ``horizon``."""
        if not 1 <= horizon <= self.max_time:
            raise ValueError(f"horizon must be between 1 and {self.max_time}")
        return self.incidence(X)[:, horizon - 1]


def aalen_johansen(duration, cause, max_time: int, code: int = DEFAULT) -> np.ndarray:
    """Cumulative incidence of one cause at months 1 to ``max_time``.

    The nonparametric counterpart of the model (Aalen and Johansen, 1978), used
    to check the level of the fitted incidence.
    """
    duration = np.asarray(duration, dtype=int)
    cause = np.asarray(cause, dtype=int)
    size = max(max_time, int(duration.max())) + 2
    exits = np.bincount(duration, minlength=size)
    at_risk = len(duration) - np.concatenate([[0], np.cumsum(exits)[:-1]])
    t = np.arange(1, max_time + 1)
    n = np.maximum(at_risk[t], 1)
    events = np.bincount(duration[cause != ACTIVE], minlength=size)[t]
    of_cause = np.bincount(duration[cause == code], minlength=size)[t]
    active = np.cumprod(1.0 - events / n)
    return np.cumsum(np.concatenate([[1.0], active[:-1]]) * of_cause / n)


def subdistribution_hazard(incidence: np.ndarray) -> np.ndarray:
    """Monthly growth of the incidence among loans that have not defaulted."""
    before = np.hstack([np.zeros((incidence.shape[0], 1)), incidence[:, :-1]])
    return (incidence - before) / np.maximum(1.0 - before, 1e-12)


def lifetime_loss(
    hazard: np.ndarray, rate: float = 0.12, lgd: float = 0.45
) -> np.ndarray:
    """Discounted expected loss per unit lent over the term of the hazard.

    New annuity loans whose term equals the number of months in ``hazard``.
    """
    n, term = hazard.shape
    return expected_credit_loss(
        PDTermStructure(hazard, term),
        np.zeros(n, dtype=int),
        np.full(n, term),
        np.ones(n),
        rate,
        lgd,
    )


def _compare(sample: CompetingSample, test_size: float, seed: int) -> list[dict]:
    """Fit both PDs on part of a sample and compare them on the rest."""
    frame = sample.frame
    X = add_engineered_features(frame)[FEATURE_COLUMNS].to_numpy(dtype=float)
    duration, cause = frame[DURATION].to_numpy(), frame[CAUSE].to_numpy()
    train, test = train_test_split(
        np.arange(len(frame)), test_size=test_size, random_state=seed
    )
    net = DiscreteTimeHazard().fit(X[train], duration[train], cause[train] == DEFAULT)
    hazards = {"prepaid loans censored": net.hazard(X[test])}
    if np.any(cause == PREPAID):
        model = CompetingRisksHazard().fit(X[train], duration[train], cause[train])
        hazards["cumulative incidence"] = model.hazard(X[test])

    true_curve = sample.true_incidence()[test]
    truth = true_curve[:, -1]
    true_loss = lifetime_loss(subdistribution_hazard(true_curve)).mean()
    score = next(iter(hazards.values()))[:, 0]
    low = score <= np.quantile(score, 0.2)
    rows = []
    for name, hazard in hazards.items():
        pd_hat = 1.0 - np.prod(1.0 - hazard, axis=1)
        rows.append(
            {
                "estimate": name,
                "mean_pd": float(pd_hat.mean()),
                "true_incidence": float(truth.mean()),
                "true_net_pd": float(sample.true_net_pd()[test].mean()),
                "ratio": float(pd_hat.mean() / truth.mean()),
                "ratio_low_risk": float(pd_hat[low].mean() / truth[low].mean()),
                "loss_ratio": float(lifetime_loss(hazard).mean() / true_loss),
            }
        )
    return rows


def competing_risks_study(
    spec: CompetingSpec | None = None,
    settings: Sequence[tuple[float, float, float]] = STUDY_SETTINGS,
    repeats: int = 5,
    test_size: float = 0.3,
) -> pd.DataFrame:
    """Compare a PD that censors prepaid loans with the cumulative incidence.

    Both are estimated from the same loans over the whole window and compared
    on a holdout with the true incidence of the simulator.

    Parameters
    ----------
    spec : CompetingSpec, optional
        Size, default rate and first seed of the samples.
    settings : sequence of tuple
        24-month prepayment probability, its link to measured risk and the
        strength of the factor absent from the data.
    repeats : int
        Samples per setting; the table gives means over them.
    test_size : float
        Share of loans in the holdout.

    Returns
    -------
    DataFrame
        ``ratio`` is the mean PD over the true incidence, ``ratio_low_risk``
        the same for the fifth of loans with the lowest estimated risk, and
        ``loss_ratio`` that of the discounted lifetime loss.
    """
    spec = spec or CompetingSpec()
    rows = []
    for prepay, link, hidden in settings:
        for r in range(repeats):
            seed = spec.seed + r
            sample = simulate_competing(
                replace(
                    spec, prepay_24=prepay, risk_link=link, hidden=hidden, seed=seed
                )
            )
            setting = {"prepay_24": prepay, "risk_link": link, "hidden": hidden}
            rows += [{**setting, **row} for row in _compare(sample, test_size, seed)]
    keys = ["prepay_24", "risk_link", "hidden", "estimate"]
    return pd.DataFrame(rows).groupby(keys, sort=False).mean().reset_index()
