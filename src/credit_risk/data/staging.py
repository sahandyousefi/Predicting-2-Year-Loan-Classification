"""Synthetic loan book observed at origination and at a reporting date.

Staging under IFRS 9 compares the credit risk of each account at the
reporting date with the risk expected at origination, which needs the
attributes at both dates. The benchmark has one snapshot, so this module
draws origination attributes from the synthetic generator, books annuity
loans with random terms and ages, and then lets a known share of accounts
deteriorate (higher utilization, new delinquencies, lower income, arrears)
and another share improve. The ``deteriorated`` flag is the ground truth that
a staging rule should recover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_risk.data.schema import FEATURES
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.portfolio.ecl import annuity_balance

_STAGING_STREAM = 404


@dataclass(frozen=True)
class StagingSpec:
    """Parameters of the synthetic loan book.

    Attributes
    ----------
    n : int
        Number of accounts.
    terms : tuple of int
        Contractual terms in months, drawn with equal probability.
    deterioration_share : float
        Share of accounts whose credit quality worsens after origination.
    improvement_share : float
        Share of accounts whose utilization falls after origination.
    annual_rate : float
        Contractual interest rate, also used as the effective interest rate.
    seed : int
        Random seed.
    """

    n: int = 4000
    terms: tuple[int, ...] = (24, 36, 48, 60)
    deterioration_share: float = 0.15
    improvement_share: float = 0.10
    annual_rate: float = 0.12
    seed: int = 0


@dataclass
class StagingSample:
    """Attributes at both dates and the loan terms at the reporting date."""

    origination: pd.DataFrame
    reporting: pd.DataFrame
    loans: pd.DataFrame


def make_staging_sample(spec: StagingSpec | None = None) -> StagingSample:
    spec = spec or StagingSpec()
    origination = make_synthetic(SyntheticSpec(n=spec.n, seed=spec.seed))[FEATURES]
    origination = origination.reset_index(drop=True)
    rng = np.random.default_rng([spec.seed, _STAGING_STREAM])
    n = spec.n

    term = rng.choice(np.asarray(spec.terms), size=n)
    months_on_book = rng.integers(1, term)
    principal = np.round(rng.lognormal(9.2, 0.5, n), -1)
    balance = annuity_balance(principal, spec.annual_rate, term, months_on_book)

    u = rng.uniform(size=n)
    worse = u < spec.deterioration_share
    better = (u >= spec.deterioration_share) & (
        u < spec.deterioration_share + spec.improvement_share
    )

    rep = origination.copy()
    rep.loc[worse, "rev_util"] = np.minimum(
        rep.loc[worse, "rev_util"] + rng.uniform(0.2, 0.5, worse.sum()), 1.5
    )
    rep.loc[worse, "late_30_59"] += 1 + rng.poisson(0.5, worse.sum())
    rep.loc[worse, "late_60_89"] += rng.binomial(1, 0.4, worse.sum())
    rep.loc[worse, "monthly_inc"] = np.round(
        rep.loc[worse, "monthly_inc"] * rng.uniform(0.7, 0.95, worse.sum())
    )
    rep.loc[better, "rev_util"] *= 0.6

    # Arrears: most deteriorated accounts are still current.
    dpd = np.zeros(n, dtype=int)
    bucket = rng.choice([0, 30, 60, 90], size=n, p=[0.6, 0.2, 0.1, 0.1])
    dpd[worse] = bucket[worse]
    stray = ~worse & (rng.uniform(size=n) < 0.01)
    dpd[stray] = 30

    loans = pd.DataFrame(
        {
            "term": term,
            "months_on_book": months_on_book,
            "remaining_term": term - months_on_book,
            "principal": principal,
            "balance": balance,
            "annual_rate": spec.annual_rate,
            "days_past_due": dpd,
            "deteriorated": worse.astype(int),
        }
    )
    return StagingSample(origination, rep, loans)
