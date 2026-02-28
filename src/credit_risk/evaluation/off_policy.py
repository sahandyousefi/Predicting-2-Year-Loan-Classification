"""Off-policy evaluation of a new cut-off from logged credit decisions.

A lender sees the outcome of an applicant only after an approval, so the
profit of a looser cut-off cannot be read from its own records. It can be
estimated when the records contain every applicant, the probability with which
each was approved, and some approvals above the old cut-off, here a small
random share. The estimators are standard in the contextual bandit
literature:

* direct: the profit predicted by an outcome model, which needs no random
  approvals and inherits every error of the model above the old cut-off;
* ips: observed profit weighted by the inverse approval probability;
* snips: the same with weights normalized to the number of applicants the new
  rule approves, which is known;
* doubly robust: the direct estimate plus the weighted residuals of the
  outcome model, unbiased when either the model or the probabilities are right.

A declined applicant earns zero, so only approvals enter the value of a rule.
All estimates are differences from the current rule, whose own approvals
cancel, and are reported per applicant.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from credit_risk.config import CostConfig
from credit_risk.data.schema import TARGET
from credit_risk.data.through_the_door import (
    ACCEPTED,
    ThroughTheDoorSpec,
    make_through_the_door,
)
from credit_risk.evaluation.thresholds import breakeven_pd
from credit_risk.features.engineering import FEATURE_COLUMNS, add_engineered_features
from credit_risk.models.reject_inference import fit_reject_inference

ESTIMATORS = ("direct", "ips", "snips", "doubly_robust")


@dataclass(frozen=True)
class LoggedDecisions:
    """One record per applicant, declined applicants included.

    ``default`` is read only where ``approved`` is true; its other entries may
    be missing. ``propensity`` is the probability of approval at the time of
    the decision.
    """

    pd_hat: np.ndarray
    propensity: np.ndarray
    approved: np.ndarray
    default: np.ndarray

    def __post_init__(self) -> None:
        sizes = {
            len(self.pd_hat),
            len(self.propensity),
            len(self.approved),
            len(self.default),
        }
        if len(sizes) != 1 or 0 in sizes:
            raise ValueError("logged columns must have the same non-zero length")
        if np.any((self.propensity < 0) | (self.propensity > 1)):
            raise ValueError("propensity must be in [0, 1]")
        if np.any(self.propensity[self.approved] == 0):
            raise ValueError("an approved applicant has propensity zero")


@dataclass(frozen=True)
class PolicyEstimate:
    """Estimated change in profit per applicant with a normal interval."""

    estimator: str
    uplift: float
    std_error: float
    lower: float
    upper: float


def approval_propensity(
    pd_hat, cutoff: float, explore: float, ceiling: float = np.inf
) -> np.ndarray:
    """Approval probability of a cut-off rule with random approvals above it.

    Applicants with a PD from ``cutoff`` up to ``ceiling`` are approved with
    probability ``explore``. A cut-off can only be evaluated up to the ceiling.
    """
    if not 0 <= explore <= 1:
        raise ValueError("explore must be in [0, 1]")
    if ceiling < cutoff:
        raise ValueError("ceiling must not be below cutoff")
    p = np.asarray(pd_hat, dtype=float)
    return np.select([p < cutoff, p < ceiling], [1.0, explore], 0.0)


def log_decisions(
    pd_hat,
    default,
    cutoff: float,
    explore: float,
    rng: np.random.Generator,
    ceiling: float = np.inf,
) -> LoggedDecisions:
    """Apply the current rule with a random approval share and hide the rest."""
    e = approval_propensity(pd_hat, cutoff, explore, ceiling)
    approved = rng.uniform(size=len(e)) < e
    y = np.where(approved, np.asarray(default, dtype=float), np.nan)
    return LoggedDecisions(np.asarray(pd_hat, dtype=float), e, approved, y)


def _profit(default: np.ndarray, cost: CostConfig) -> np.ndarray:
    """Profit of an approved loan; a PD in place of the outcome gives its mean."""
    return cost.ead * (cost.margin - (cost.margin + cost.lgd) * default)


def estimate_uplift(
    log: LoggedDecisions,
    current: float,
    proposed: float,
    cost: CostConfig,
    estimator: str = "doubly_robust",
    confidence: float = 0.95,
) -> PolicyEstimate:
    """Change in profit per applicant from moving the cut-off.

    Parameters
    ----------
    log
        Decisions taken under the current rule, with their probabilities.
    current, proposed
        PD cut-offs; applicants strictly below are approved.
    cost
        LGD, exposure and margin.
    estimator
        One of :data:`ESTIMATORS`. The outcome model of ``direct`` and
        ``doubly_robust`` is ``log.pd_hat``, which must have been fitted on
        earlier data; a model fitted on the log itself needs cross-fitting.
    confidence
        Two-sided level of the normal interval. For ``direct`` the interval
        covers sampling of applicants only, not error of the model.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"unknown estimator '{estimator}', choose from {ESTIMATORS}")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    n = len(log.pd_hat)
    # +1 for applicants only the proposed rule approves, -1 for the reverse.
    change = (log.pd_hat < proposed).astype(float) - (log.pd_hat < current)
    moved = change != 0
    if estimator != "direct" and np.any(log.propensity[moved] == 0):
        raise ValueError(
            "the cut-offs differ on applicants that were never approved; "
            "only the direct estimator is defined there"
        )
    model = _profit(log.pd_hat, cost)
    seen = moved & log.approved
    weight = np.zeros(n)
    weight[seen] = 1 / log.propensity[seen]
    observed = np.zeros(n)
    observed[seen] = _profit(log.default[seen], cost)

    if estimator == "direct":
        terms = change * model
    elif estimator == "ips":
        terms = change * weight * observed
    elif estimator == "doubly_robust":
        terms = change * (model + weight * (observed - model))
    else:
        if not seen.any():
            raise ValueError("no outcome was observed between the two cut-offs")
        mean = float(weight @ observed / weight.sum())
        # Linearization of share x ratio, the share being observed exactly.
        residual = weight * (observed - mean) * moved.sum() / weight.sum()
        terms = change * (mean + residual)
    uplift = float(terms.mean())
    std_error = float(terms.std(ddof=1) / np.sqrt(n))
    half = float(norm.ppf(0.5 + confidence / 2)) * std_error
    return PolicyEstimate(estimator, uplift, std_error, uplift - half, uplift + half)


@dataclass(frozen=True)
class OffPolicyStudy:
    """Estimator comparison, with the quantities it was run under."""

    table: pd.DataFrame
    true_uplift: float
    current: float
    proposed: float
    share_between: float
    mean_pd_between: float
    default_rate_between: float


def off_policy_study(
    cost: CostConfig,
    current: float = 0.08,
    proposed: float | None = None,
    explore: Sequence[float] = (0.0, 0.05, 0.1, 0.25, 0.5),
    n_log: int = 20_000,
    n_population: int = 200_000,
    hidden_signal: float = 0.25,
    repeats: int = 500,
    confidence: float = 0.95,
    seed: int = 0,
) -> OffPolicyStudy:
    """Repeat logging and estimation on applicants whose outcomes are known.

    The PD model is fitted on the approvals of an earlier policy, so it is
    optimistic about declined applicants when ``hidden_signal`` is positive.
    The current rule approves below ``current``, plus a random share of the
    applicants between the two cut-offs. Every repetition draws ``n_log``
    applicants from a separate population, logs decisions and estimates the
    uplift of ``proposed`` (the break-even PD by default). The truth is the
    uplift in the population.

    ``explore_cost`` is the expected profit per applicant given up by the
    random approvals, negative when they earn money, and
    ``explore_cost_all`` the same if they were drawn from every declined
    applicant, which gives the estimators no further information.
    """
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    proposed = breakeven_pd(cost) if proposed is None else proposed
    history = _applicants(20_000, hidden_signal, seed)
    population = _applicants(n_population, hidden_signal, seed + 1)
    model = fit_reject_inference(
        "kgb",
        history[FEATURE_COLUMNS],
        history[TARGET].to_numpy(),
        history[ACCEPTED].to_numpy(),
    )
    pd_hat = model.predict_proba(population[FEATURE_COLUMNS])[:, 1]
    y = population[TARGET].to_numpy(dtype=float)
    gain = _profit(y, cost)
    change = (pd_hat < proposed).astype(float) - (pd_hat < current)
    between = change != 0
    if not between.any():
        raise ValueError("no applicant lies between the two cut-offs")
    truth = float((change * gain).mean())
    ceiling = max(current, proposed)
    above = pd_hat >= current

    rng = np.random.default_rng(seed)
    rows = []
    for share in explore:
        names = ESTIMATORS if share > 0 or proposed <= current else ("direct",)
        draws: dict[str, list[PolicyEstimate]] = {name: [] for name in names}
        for _ in range(repeats):
            idx = rng.integers(len(y), size=n_log)
            log = log_decisions(pd_hat[idx], y[idx], current, share, rng, ceiling)
            for name in names:
                draws[name].append(
                    estimate_uplift(log, current, proposed, cost, name, confidence)
                )
        for name, estimates in draws.items():
            value = np.array([e.uplift for e in estimates])
            low = np.array([e.lower for e in estimates])
            high = np.array([e.upper for e in estimates])
            rows.append(
                {
                    "explore": share,
                    "estimator": name,
                    "mean_uplift": value.mean(),
                    "bias": value.mean() - truth,
                    "sd": value.std(ddof=1),
                    "rmse": np.sqrt(np.mean((value - truth) ** 2)),
                    "coverage": np.mean((low <= truth) & (truth <= high)),
                    "right_sign": np.mean(np.sign(value) == np.sign(truth)),
                    "explore_cost": -share
                    * (gain * (above & (pd_hat < ceiling))).mean(),
                    "explore_cost_all": -share * (gain * above).mean(),
                }
            )
    return OffPolicyStudy(
        table=pd.DataFrame(rows),
        true_uplift=truth,
        current=current,
        proposed=proposed,
        share_between=float(between.mean()),
        mean_pd_between=float(pd_hat[between].mean()),
        default_rate_between=float(y[between].mean()),
    )


def _applicants(n: int, hidden_signal: float, seed: int) -> pd.DataFrame:
    spec = ThroughTheDoorSpec(n=n, hidden_signal=hidden_signal, seed=seed)
    return add_engineered_features(make_through_the_door(spec))
