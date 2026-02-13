"""Validation figures from predictions and evaluation tables.

Every function takes arrays or tables produced elsewhere in the package and
returns a ``matplotlib.figure.Figure``. Figures are created without pyplot,
so they hold no global state, work under any backend and are released when
they go out of scope. Requires the ``report`` extra.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from credit_risk.config import CostConfig
from credit_risk.evaluation.calibration import reliability_table
from credit_risk.evaluation.metrics import ks_statistic, lift_gain_table
from credit_risk.evaluation.thresholds import breakeven_pd, profit_curve

Scores = Mapping[str, np.ndarray]

GOOD_COLOR = "#1f77b4"
BAD_COLOR = "#d62728"
REFERENCE_STYLE: dict[str, Any] = {"color": "0.6", "linestyle": "--", "linewidth": 1}


def _figure(width: float = 5.5, height: float = 4.0) -> tuple[Figure, Axes]:
    fig = Figure(figsize=(width, height), layout="constrained")
    return fig, fig.subplots()


def roc_figure(y_true, scores: Scores) -> Figure:
    """ROC curves of one or more models scored on the same applicants."""
    fig, ax = _figure()
    for name, p in scores.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_true, p):.3f})")
    ax.plot([0, 1], [0, 1], **REFERENCE_STYLE)
    ax.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1),
        title="ROC curve",
    )
    ax.legend(loc="lower right", fontsize="small")
    return fig


def reliability_figure(y_true, probs: Scores, n_bins: int = 10) -> Figure:
    """Observed default rate against mean predicted PD in quantile bins."""
    fig, ax = _figure()
    upper = 0.0
    for name, p in probs.items():
        t = reliability_table(y_true, p, n_bins)
        brier = brier_score_loss(y_true, p)
        ax.plot(
            t["mean_pred"],
            t["observed"],
            marker="o",
            label=f"{name} (Brier {brier:.3f})",
        )
        upper = max(upper, t["mean_pred"].max(), t["observed"].max())
    upper = min(1.0, upper * 1.05)
    ax.plot([0, upper], [0, upper], **REFERENCE_STYLE)
    ax.set(
        xlabel="Mean predicted PD",
        ylabel="Observed default rate",
        xlim=(0, upper),
        ylim=(0, upper),
        title=f"Reliability, {n_bins} quantile bins",
    )
    ax.legend(loc="upper left", fontsize="small")
    return fig


def gain_figure(y_true, scores: Scores, n_bins: int = 20) -> Figure:
    """Cumulative share of defaults captured when declining the riskiest first."""
    fig, ax = _figure()
    for name, p in scores.items():
        t = lift_gain_table(y_true, p, n_bins)
        share = np.concatenate([[0.0], t["count"].cumsum() / t["count"].sum()])
        ax.plot(share, np.concatenate([[0.0], t["cum_gain"]]), label=name)
    y = np.asarray(y_true)
    base = y.mean()
    ax.plot([0, base, 1], [0, 1, 1], color="0.3", linewidth=1, label="perfect")
    ax.plot([0, 1], [0, 1], **REFERENCE_STYLE, label="random")
    ax.set(
        xlabel="Share of applicants, highest PD first",
        ylabel="Share of defaults captured",
        xlim=(0, 1),
        ylim=(0, 1.02),
        title="Cumulative gain",
    )
    ax.legend(loc="lower right", fontsize="small")
    return fig


def score_distribution_figure(y_true, pd_hat, bins: int = 40) -> Figure:
    """Densities of predicted PD for goods and bads, with the KS distance."""
    y = np.asarray(y_true)
    p = np.asarray(pd_hat, dtype=float)
    fig, ax = _figure()
    edges = np.linspace(p.min(), p.max(), bins + 1)
    ax.hist(
        p[y == 0],
        bins=list(edges),
        density=True,
        alpha=0.5,
        color=GOOD_COLOR,
        label="good",
    )
    ax.hist(
        p[y == 1],
        bins=list(edges),
        density=True,
        alpha=0.5,
        color=BAD_COLOR,
        label="bad",
    )
    ax.set(
        xlabel="Predicted PD",
        ylabel="Density",
        title=f"Score separation, KS {ks_statistic(y, p):.3f}",
    )
    ax.legend(fontsize="small")
    return fig


def profit_figure(y_true, pd_hat, cost: CostConfig) -> Figure:
    """Profit per applicant and approval rate against the PD cut-off.

    Marks the empirical optimum and the break-even PD implied by the cost
    assumptions; the two coincide only when PDs are calibrated.
    """
    curve = profit_curve(y_true, pd_hat, cost)
    best = curve.loc[curve["profit_per_applicant"].idxmax()]
    fig, ax = _figure()
    ax.plot(curve["threshold"], curve["profit_per_applicant"], color="0.1")
    ax.axvline(
        best["threshold"],
        color=GOOD_COLOR,
        linewidth=1,
        label=f"empirical optimum {best['threshold']:.3f}",
    )
    ax.axvline(
        breakeven_pd(cost),
        color=BAD_COLOR,
        linewidth=1,
        linestyle=":",
        label=f"break-even PD {breakeven_pd(cost):.3f}",
    )
    ax.axhline(0, **REFERENCE_STYLE)
    ax.set(
        xlabel="Approve if PD below",
        ylabel="Profit per applicant (share of EAD)",
        xlim=(0, 1),
        title="Profit curve",
    )
    twin = ax.twinx()
    twin.plot(curve["threshold"], curve["approval_rate"], color="0.6", linewidth=1)
    twin.set(ylabel="Approval rate", ylim=(0, 1))
    ax.legend(loc="lower right", fontsize="small")
    return fig


def ice_figure(ice: pd.DataFrame, feature: str, n_lines: int = 50) -> Figure:
    """ICE curves for a sample of applicants with the partial dependence."""
    fig, ax = _figure()
    grid = ice.columns.to_numpy(dtype=float)
    sample = ice.iloc[:n_lines].to_numpy()
    ax.plot(grid, sample.T, color="0.7", linewidth=0.6, alpha=0.6)
    ax.plot(grid, ice.mean(axis=0).to_numpy(), color=BAD_COLOR, linewidth=2)
    ax.set(xlabel=feature, ylabel="Predicted PD", title=f"PDP and ICE: {feature}")
    return fig


def vintage_figure(by_vintage: pd.DataFrame) -> Figure:
    """Default rate, mean PD and AUC by application month.

    Takes ``OOTReport.by_vintage``; out-of-time months are shaded.
    """
    fig = Figure(figsize=(7.5, 4.0), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(by_vintage))
    ax.plot(x, by_vintage["default_rate"], marker="o", label="default rate")
    ax.plot(x, by_vintage["mean_pd"], marker="s", label="mean PD")
    if "period" in by_vintage:
        oot = np.flatnonzero(by_vintage["period"].to_numpy() == "out_of_time")
        if len(oot):
            ax.axvspan(oot[0] - 0.5, x[-1] + 0.5, color="0.92", label="out of time")
    ax.set(ylabel="Rate", xlabel="Application month", title="Performance by vintage")
    step = max(1, len(x) // 8)
    ax.set_xticks(x[::step], by_vintage["vintage"].iloc[::step], rotation=45)
    twin = ax.twinx()
    twin.plot(x, by_vintage["roc_auc"], color="0.3", linestyle="--", label="AUC")
    twin.set(ylabel="ROC-AUC", ylim=(0.5, 1.0))
    lines = ax.get_legend_handles_labels()
    extra = twin.get_legend_handles_labels()
    ax.legend(lines[0] + extra[0], lines[1] + extra[1], fontsize="small")
    return fig


def save_figure(fig: Figure, path: str | Path, dpi: int = 150) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    return path


def figure_to_base64(fig: Figure, dpi: int = 110) -> str:
    """PNG encoding of a figure for embedding in a self-contained HTML file."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return base64.b64encode(buf.getvalue()).decode("ascii")
