"""Sensitivity of the cut-off and its economics to cost assumptions.

LGD, EAD and margin are inputs set by assumption, so the decision layer
should show how much they matter. Two views are provided: a grid over the
assumptions with the re-optimized cut-off at each point, and a one-at-a-time
(tornado) view that separates the effect of a wrong assumption on profit at
the current cut-off from the profit that re-optimizing would recover.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from credit_risk.config import CostConfig
from credit_risk.evaluation.thresholds import breakeven_pd, optimal_threshold


def profit_at(y_true, pd_hat, threshold: float, cost: CostConfig) -> dict[str, float]:
    """Approval rate, bad rate and profit per applicant when approving PD < t."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(pd_hat, dtype=float)
    approved = p < threshold
    gain = np.where(y == 1, -cost.lgd, cost.margin) * cost.ead
    return {
        "approval_rate": float(approved.mean()),
        "bad_rate_approved": float(y[approved].mean()) if approved.any() else 0.0,
        "profit_per_applicant": float(gain[approved].sum() / len(y)),
    }


def cutoff_grid(
    y_true,
    pd_hat,
    base: CostConfig,
    lgd: Sequence[float] | None = None,
    margin: Sequence[float] | None = None,
    ead: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Cut-off and economics over a grid of cost assumptions.

    For every combination the table gives the break-even PD, the empirical
    profit-maximizing cut-off with its approval rate, bad rate and profit,
    and the profit that the base cut-off would earn under that combination.
    The difference is the regret of keeping the base cut-off.
    """
    lgd = list(lgd) if lgd is not None else [base.lgd]
    margin = list(margin) if margin is not None else [base.margin]
    ead = list(ead) if ead is not None else [base.ead]
    base_t = optimal_threshold(y_true, pd_hat, base).threshold
    rows = []
    for g, m, e in itertools.product(lgd, margin, ead):
        cost = CostConfig(lgd=g, ead=e, margin=m)
        best = optimal_threshold(y_true, pd_hat, cost)
        at_base = profit_at(y_true, pd_hat, base_t, cost)
        rows.append(
            {
                "lgd": g,
                "margin": m,
                "ead": e,
                "breakeven_pd": breakeven_pd(cost),
                "threshold": best.threshold,
                "approval_rate": best.approval_rate,
                "bad_rate_approved": best.bad_rate_approved,
                "profit": best.profit_per_applicant,
                "profit_base_cutoff": at_base["profit_per_applicant"],
                "regret": best.profit_per_applicant - at_base["profit_per_applicant"],
            }
        )
    return pd.DataFrame(rows)


def tornado(
    y_true,
    pd_hat,
    base: CostConfig,
    rel_change: float = 0.25,
    parameters: Sequence[str] = ("lgd", "margin", "ead"),
) -> pd.DataFrame:
    """One-at-a-time sensitivity of profit to each cost parameter.

    Each parameter is moved down and up by ``rel_change`` (LGD capped at one)
    with the others at their base values. Rows are sorted by the swing in
    profit at the base cut-off, largest first, which is the order of a
    tornado chart.
    """
    if not 0 < rel_change < 1:
        raise ValueError("rel_change must be in (0, 1)")
    base_t = optimal_threshold(y_true, pd_hat, base).threshold
    base_profit = profit_at(y_true, pd_hat, base_t, base)["profit_per_applicant"]
    rows = []
    for name in parameters:
        value = getattr(base, name)
        out = {"parameter": name, "base": value}
        for side, factor in (("low", 1 - rel_change), ("high", 1 + rel_change)):
            new = value * factor
            if name == "lgd":
                new = min(new, 1.0)
            cost = replace(base, **{name: new})
            fixed = profit_at(y_true, pd_hat, base_t, cost)["profit_per_applicant"]
            best = optimal_threshold(y_true, pd_hat, cost)
            out[f"{side}_value"] = new
            out[f"{side}_profit_base_cutoff"] = fixed - base_profit
            out[f"{side}_profit_reoptimized"] = best.profit_per_applicant - base_profit
            out[f"{side}_threshold"] = best.threshold
        out["swing"] = abs(
            out["high_profit_base_cutoff"] - out["low_profit_base_cutoff"]
        )
        rows.append(out)
    return pd.DataFrame(rows).sort_values("swing", ascending=False, ignore_index=True)
