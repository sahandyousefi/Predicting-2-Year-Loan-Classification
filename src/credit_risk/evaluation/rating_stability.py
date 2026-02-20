"""Stability of rating grades across model refits.

A rating system is refitted as new vintages mature. Each refit can be
better on its own data and still be a poor rating system if it reshuffles
borrowers between grades without cause, because limits, pricing and
provisions are set by grade. This module refits a model on rolling windows
of synthetic vintages and scores every refit on the same out-of-time panel.
Two properties are measured:

* rank order: for each refit, Kendall's tau-b between the grade index and
  the observed default rate of the grade on the panel. A value of one means
  that default rates rise strictly from the best to the worst grade;
* migration: for consecutive refits, the matrix
  :math:`P_{jk} = \\Pr(\\text{grade } k \\text{ under refit } t+1 \\mid
  \\text{grade } j \\text{ under refit } t)` on the same borrowers, with the
  share that keeps its grade, the share within one notch, the mean absolute
  notch change and the Shorrocks (1978) mobility index
  :math:`M = (K - \\operatorname{tr} P) / (K - 1)`, computed over the ``K``
  grades with borrowers under refit ``t``.

All refits use the same master scale, so a migration reflects a change in
the PD of a borrower and not a change of grade boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.data.vintage import VINTAGE_COLUMN
from credit_risk.features.engineering import build_xy
from credit_risk.models.linear import make_logistic
from credit_risk.models.registry import build_model
from credit_risk.portfolio.master_scale import MasterScale, grade_report


def _fit(model: str, X: pd.DataFrame, y: pd.Series, seed: int):
    if model == "logistic":
        # Unweighted, so that PDs map to grades on the observed default scale.
        clf = make_logistic(C=1.0, class_weight=None, random_state=seed)
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)]).fit(X, y)
    return build_model(model).fit(X, y)


def refit_schedule(
    months: pd.PeriodIndex, window: int, step: int, panel_months: int
) -> tuple[list[tuple[pd.Period, pd.Period]], pd.Period]:
    """Training windows ``[start, end)`` and the first month of the panel.

    Windows of ``window`` months move forward by ``step`` and all end before
    the panel, which is the last ``panel_months`` months.
    """
    months = pd.PeriodIndex(sorted(set(months)), freq="M")
    if len(months) < window + panel_months:
        raise ValueError("not enough months for one window and the panel")
    panel_start = months[-panel_months]
    ends = []
    end = panel_start
    while (end - window) >= months[0]:
        ends.append(end)
        end = end - step
    if len(ends) < 2:
        raise ValueError("the schedule needs at least two refits")
    return [(e - window, e) for e in reversed(ends)], panel_start


def rank_order_tau(report: pd.DataFrame, min_n: int = 30) -> float:
    """Kendall's tau-b between grade order and observed default rate."""
    rows = report[report["n"] >= min_n]
    if len(rows) < 2:
        return float("nan")
    tau, _ = kendalltau(np.arange(len(rows)), rows["default_rate"].to_numpy())
    return float(tau)


def migration_matrix(
    grade_from: np.ndarray, grade_to: np.ndarray, n_grades: int
) -> pd.DataFrame:
    """Counts of borrowers by grade under two refits (rows: earlier refit)."""
    counts = np.zeros((n_grades, n_grades), dtype=int)
    np.add.at(counts, (np.asarray(grade_from), np.asarray(grade_to)), 1)
    return pd.DataFrame(counts)


def migration_summary(counts: pd.DataFrame) -> dict[str, float]:
    """Stability statistics of a migration count matrix."""
    c = counts.to_numpy(dtype=float)
    total = c.sum()
    k = np.arange(len(c))
    notch = np.abs(k[:, None] - k[None, :])
    occupied = c.sum(axis=1) > 0
    probs = c[occupied] / c[occupied].sum(axis=1, keepdims=True)
    trace = probs[np.arange(len(probs)), k[occupied]].sum()
    n_rows = int(occupied.sum())
    return {
        "stay": float(np.trace(c) / total),
        "within_one": float(c[notch <= 1].sum() / total),
        # Grade 0 is the best grade, so moves below the diagonal are upgrades.
        "upgrade": float(np.tril(c, -1).sum() / total),
        "downgrade": float(np.triu(c, 1).sum() / total),
        "mean_abs_notch": float((c * notch).sum() / total),
        "shorrocks": float((n_rows - trace) / (n_rows - 1)) if n_rows > 1 else 0.0,
    }


@dataclass
class StabilityResult:
    refits: pd.DataFrame
    migrations: pd.DataFrame
    matrices: list[pd.DataFrame]
    grade_reports: list[pd.DataFrame]


def rating_stability(
    df: pd.DataFrame,
    scale: MasterScale,
    window: int = 12,
    step: int = 2,
    panel_months: int = 4,
    model: str = "logistic",
    min_n: int = 30,
    seed: int = 0,
) -> StabilityResult:
    """Refit on rolling windows and compare the grades of the refits on a panel.

    Parameters
    ----------
    df : DataFrame
        Labeled data with a ``vintage`` column.
    scale : MasterScale
        Grades used by every refit.
    window, step : int
        Length of each training window and the move between refits, in months.
    panel_months : int
        Number of final months held out as the common scoring panel.
    model : str
        ``"logistic"`` (unweighted) or a registry model name.
    min_n : int
        Grades with fewer panel borrowers are left out of the rank order test.
    seed : int
        Seed of the model fits.
    """
    if VINTAGE_COLUMN not in df.columns:
        raise ValueError(f"'{VINTAGE_COLUMN}' column is required")
    months = df[VINTAGE_COLUMN].astype("period[M]")
    windows, panel_start = refit_schedule(
        pd.PeriodIndex(months), window, step, panel_months
    )
    X_panel, y_panel = build_xy(df[months >= panel_start])
    y_p = y_panel.to_numpy()

    grades, rows, reports = [], [], []
    for start, end in windows:
        X, y = build_xy(df[(months >= start) & (months < end)])
        p = _fit(model, X, y, seed).predict_proba(X_panel)[:, 1]
        report = grade_report(y_p, p, scale)
        grades.append(scale.assign(p))
        reports.append(report)
        rows.append(
            {
                "refit": f"{start}..{end - 1}",
                "n_train": len(y),
                "panel_auc": float(roc_auc_score(y_p, p)),
                "obs_exp": float(y_p.sum() / p.sum()),
                "grades_used": int((report["n"] >= min_n).sum()),
                "kendall_tau": rank_order_tau(report, min_n),
            }
        )
    refits = pd.DataFrame(rows)

    matrices, mig_rows = [], []
    n_grades = len(scale.labels)
    for t in range(len(grades) - 1):
        counts = migration_matrix(grades[t], grades[t + 1], n_grades)
        counts.index = counts.columns = list(scale.labels)
        matrices.append(counts)
        tau, _ = kendalltau(grades[t], grades[t + 1])
        mig_rows.append(
            {
                "from": refits["refit"][t],
                "to": refits["refit"][t + 1],
                **migration_summary(counts),
                "grade_tau": float(tau),
            }
        )
    return StabilityResult(refits, pd.DataFrame(mig_rows), matrices, reports)
