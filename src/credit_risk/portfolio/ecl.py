"""IFRS 9 style staging and expected credit loss.

At a reporting date an account with ``a`` months on book, remaining term
``R`` and outstanding balance ``B`` has expected credit loss over the next
``H`` months

.. math::

    \\mathrm{ECL}_H = \\sum_{k=1}^{\\min(H, R)}
        \\frac{F_{a+k} - F_{a+k-1}}{S_a}\\,
        \\mathrm{LGD}\\,\\mathrm{EAD}_k\\,(1 + i)^{-k},

where :math:`F` and :math:`S` are the cumulative PD and survival curves of
the account (see :mod:`credit_risk.portfolio.term_structure`), the PD terms
are marginal PDs conditional on survival to the reporting date, ``EAD_k`` is
the scheduled balance at the start of month ``k`` of an annuity loan and
``i`` is the monthly effective interest rate used for discounting.

Stage 1 accounts carry 12-month ECL, stage 2 accounts lifetime ECL and stage
3 (credit-impaired) accounts ``LGD * B``. An account moves to stage 2 on a
significant increase in credit risk: the lifetime PD over the remaining term,
measured now, against the PD for the same period expected at origination,
with a relative and an absolute threshold, and a 30 days past due backstop
(IASB, 2014, paragraphs 5.5.3, 5.5.9 and 5.5.11).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_risk.portfolio.term_structure import PDTermStructure


def annuity_balance(principal, annual_rate, term, months_paid) -> np.ndarray:
    """Outstanding balance of an annuity loan after ``months_paid`` payments."""
    i = np.asarray(annual_rate, dtype=float) / 12.0
    n = np.asarray(term, dtype=float)
    k = np.asarray(months_paid, dtype=float)
    p = np.asarray(principal, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (1 + i) ** n
        bal = p * (g - (1 + i) ** k) / (g - 1)
    linear = p * (1 - k / n)
    return np.clip(np.where(i > 0, bal, linear), 0.0, None)


def conditional_marginal_pd(
    ts: PDTermStructure, months_on_book, remaining_term
) -> np.ndarray:
    """Marginal PD of each future month given survival to the reporting date.

    Returns an ``(n, max(remaining_term))`` array whose column ``k - 1`` is
    the probability of default in month ``k`` after the reporting date; it is
    zero after the end of each contract.
    """
    a = np.asarray(months_on_book, dtype=int)
    r = np.asarray(remaining_term, dtype=int)
    if np.any(r < 1):
        raise ValueError("remaining_term must be at least 1")
    if np.any(a + r > ts.max_months):
        raise ValueError(
            f"months on book plus remaining term exceed {ts.max_months} months"
        )
    f = np.hstack([np.zeros((len(a), 1)), ts.cumulative])
    k = np.arange(1, int(r.max()) + 1)
    end = np.minimum(a[:, None] + k[None, :], ts.max_months)
    rows = np.arange(len(a))[:, None]
    step = f[rows, end] - f[rows, end - 1]
    survival = 1.0 - f[np.arange(len(a)), a]
    out = step / np.maximum(survival, 1e-12)[:, None]
    return np.where(k[None, :] <= r[:, None], out, 0.0)


def expected_credit_loss(
    ts: PDTermStructure,
    months_on_book,
    remaining_term,
    balance,
    annual_rate,
    lgd,
    horizon: int | None = None,
) -> np.ndarray:
    """Discounted ECL over ``horizon`` months, or over the remaining term."""
    r = np.asarray(remaining_term, dtype=int)
    m = conditional_marginal_pd(ts, months_on_book, r)
    k = np.arange(1, m.shape[1] + 1)
    if horizon is not None:
        m = np.where(k[None, :] <= horizon, m, 0.0)
    rate = np.broadcast_to(np.asarray(annual_rate, dtype=float), r.shape)
    ead = annuity_balance(
        np.asarray(balance, dtype=float)[:, None],
        rate[:, None],
        r[:, None],
        k[None, :] - 1,
    )
    discount = (1 + rate[:, None] / 12.0) ** (-k[None, :])
    lgd_arr = np.broadcast_to(np.asarray(lgd, dtype=float), r.shape)
    return lgd_arr * (m * ead * discount).sum(axis=1)


def forward_lifetime_pd(ts: PDTermStructure, months_on_book, remaining_term):
    """PD over the remaining term given survival to the reporting date."""
    return conditional_marginal_pd(ts, months_on_book, remaining_term).sum(axis=1)


@dataclass(frozen=True)
class StagingRule:
    """Thresholds for a significant increase in credit risk.

    Attributes
    ----------
    relative : float
        Minimum ratio of current to origination lifetime PD.
    absolute : float
        Minimum increase in lifetime PD; stops low-risk accounts from moving
        on small absolute changes.
    backstop_dpd : int
        Days past due that move an account to stage 2 regardless of PD.
    default_dpd : int
        Days past due at which an account is credit-impaired (stage 3).
    """

    relative: float = 2.0
    absolute: float = 0.01
    backstop_dpd: int = 30
    default_dpd: int = 90


def assign_stage(
    pd_now, pd_origination, days_past_due, rule: StagingRule | None = None
) -> np.ndarray:
    """Stage 1, 2 or 3 per account."""
    rule = rule or StagingRule()
    now = np.asarray(pd_now, dtype=float)
    orig = np.asarray(pd_origination, dtype=float)
    dpd = np.asarray(days_past_due, dtype=float)
    sicr = (now >= rule.relative * orig) & (now - orig >= rule.absolute)
    stage = np.where(sicr | (dpd >= rule.backstop_dpd), 2, 1)
    return np.where(dpd >= rule.default_dpd, 3, stage)


def staging_table(
    ts_origination: PDTermStructure,
    ts_reporting: PDTermStructure,
    loans: pd.DataFrame,
    lgd: float = 0.45,
    rule: StagingRule | None = None,
) -> pd.DataFrame:
    """Stage, PDs and allowance per account.

    ``loans`` needs ``months_on_book``, ``remaining_term``, ``balance``,
    ``annual_rate`` and ``days_past_due``. Both term structures start at
    origination: the first uses the attributes at origination, the second
    those at the reporting date.
    """
    a = loans["months_on_book"].to_numpy(dtype=int)
    r = loans["remaining_term"].to_numpy(dtype=int)
    b = loans["balance"].to_numpy(dtype=float)
    rate = loans["annual_rate"].to_numpy(dtype=float)
    pd_orig = forward_lifetime_pd(ts_origination, a, r)
    pd_life = forward_lifetime_pd(ts_reporting, a, r)
    m = conditional_marginal_pd(ts_reporting, a, r)
    pd_12 = m[:, :12].sum(axis=1)
    stage = assign_stage(pd_life, pd_orig, loans["days_past_due"], rule)
    ecl_12 = expected_credit_loss(ts_reporting, a, r, b, rate, lgd, horizon=12)
    ecl_life = expected_credit_loss(ts_reporting, a, r, b, rate, lgd)
    allowance = np.select([stage == 1, stage == 2], [ecl_12, ecl_life], lgd * b)
    return pd.DataFrame(
        {
            "stage": stage,
            "balance": b,
            "pd_lifetime_origination": pd_orig,
            "pd_12m": pd_12,
            "pd_lifetime": pd_life,
            "ecl_12m": ecl_12,
            "ecl_lifetime": ecl_life,
            "allowance": allowance,
        },
        index=loans.index,
    )


def stage_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Accounts, balance, allowance and coverage ratio per stage and in total."""
    g = table.groupby("stage")
    out = pd.DataFrame(
        {
            "accounts": g.size(),
            "balance": g["balance"].sum(),
            "ecl_12m": g["ecl_12m"].sum(),
            "ecl_lifetime": g["ecl_lifetime"].sum(),
            "allowance": g["allowance"].sum(),
        }
    )
    out.loc["total"] = out.sum()
    out["accounts"] = out["accounts"].astype(int)
    out["coverage"] = out["allowance"] / out["balance"]
    return out.reset_index()


def threshold_sensitivity(
    ts_origination: PDTermStructure,
    ts_reporting: PDTermStructure,
    loans: pd.DataFrame,
    relative=(1.5, 2.0, 2.5, 3.0),
    lgd: float = 0.45,
    absolute: float = 0.01,
) -> pd.DataFrame:
    """Stage 2 share and total allowance for several relative thresholds.

    When the true deterioration of each account is known (column
    ``deteriorated`` of ``loans``, as in the synthetic sample), precision and
    recall of the flag "stage 2 or 3" against it are reported as well.
    """
    rows = []
    for rel in relative:
        t = staging_table(
            ts_origination, ts_reporting, loans, lgd, StagingRule(rel, absolute)
        )
        row = {
            "relative_threshold": rel,
            "stage_2_share": float((t["stage"] == 2).mean()),
            "allowance": float(t["allowance"].sum()),
        }
        if "deteriorated" in loans:
            flag = (t["stage"] >= 2).to_numpy()
            truth = loans["deteriorated"].to_numpy(dtype=bool)
            hit = float((flag & truth).sum())
            row["precision"] = hit / max(flag.sum(), 1)
            row["recall"] = hit / max(truth.sum(), 1)
        rows.append(row)
    return pd.DataFrame(rows)
