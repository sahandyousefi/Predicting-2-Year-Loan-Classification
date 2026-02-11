"""Self-contained HTML validation report for a trained model bundle.

The report is built from a saved ``ModelBundle`` and a labeled sample that
was not used for training, normally the ``holdout.csv`` written by
``credit-risk train``. Figures are embedded as PNG data, so the file can be
archived or attached to a validation ticket without its dependencies.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk import __version__
from credit_risk.config import CostConfig
from credit_risk.data.schema import TARGET
from credit_risk.evaluation.bootstrap import decision_metrics, metric_intervals
from credit_risk.evaluation.calibration import calibration_summary
from credit_risk.evaluation.metrics import lift_gain_table
from credit_risk.evaluation.thresholds import breakeven_pd, optimal_threshold
from credit_risk.explain.fairness import AGE_LABELS, age_band, group_report
from credit_risk.features.engineering import add_engineered_features
from credit_risk.models.persistence import ModelBundle
from credit_risk.models.prior_shift import calibration_in_the_large
from credit_risk.monitoring.drift import drift_report, score_psi
from credit_risk.reporting import figures

STYLE = """
body { font-family: Georgia, serif; max-width: 960px; margin: 2em auto;
       padding: 0 16px; color: #222; background: #fff; line-height: 1.45; }
h1 { font-size: 1.6em; border-bottom: 2px solid #222; padding-bottom: 0.2em; }
h2 { font-size: 1.25em; margin-top: 2em; border-bottom: 1px solid #bbb; }
table { border-collapse: collapse; margin: 0.8em 0; font-size: 0.85em;
        font-family: Helvetica, Arial, sans-serif; }
th, td { border: 1px solid #ccc; padding: 3px 8px; text-align: right; }
th { background: #f2f2f2; }
td:first-child, th:first-child { text-align: left; }
.figures { display: flex; flex-wrap: wrap; gap: 12px; }
.figures img { max-width: 100%; width: 460px; border: 1px solid #eee; }
.note { color: #555; font-size: 0.9em; }
.flag { color: #a00; font-weight: bold; }
"""


@dataclass
class ReportSection:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    tables: list[pd.DataFrame] = field(default_factory=list)
    images: list[str] = field(default_factory=list)


def _table_html(table: pd.DataFrame, digits: int = 4) -> str:
    return table.to_html(
        index=False,
        border=0,
        float_format=lambda v: f"{v:.{digits}f}",
        na_rep="",
    )


def _section_html(section: ReportSection) -> str:
    parts = [f"<h2>{html.escape(section.title)}</h2>"]
    parts += [f"<p>{p}</p>" for p in section.paragraphs]
    parts += [_table_html(t) for t in section.tables]
    if section.images:
        imgs = "".join(
            f'<img alt="figure" src="data:image/png;base64,{b64}">'
            for b64 in section.images
        )
        parts.append(f'<div class="figures">{imgs}</div>')
    return "\n".join(parts)


def _key_values(items: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        {"item": list(items), "value": [str(v) for v in items.values()]}
    )


def score_holdout(
    bundle: ModelBundle, holdout: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Model inputs, labels and predicted PDs for a labeled raw sample."""
    if TARGET not in holdout.columns:
        raise ValueError(f"holdout sample needs the '{TARGET}' column")
    X = add_engineered_features(holdout)[bundle.features]
    y = holdout[TARGET].astype(int).to_numpy()
    return X, y, bundle.model.predict_proba(X)[:, 1]


def _run_section(
    bundle: ModelBundle, n: int, base_rate: float, run_info: dict | None
) -> ReportSection:
    items: dict[str, Any] = {
        "model": type(bundle.model).__name__,
        "features": len(bundle.features),
        "stored cut-off": f"{bundle.threshold:.4f}",
        "bundle package version": bundle.package_version,
        "holdout applicants": n,
        "holdout default rate": f"{base_rate:.4f}",
    }
    info = run_info or {}
    for key in ("config_hash", "data_hash", "n_rows", "git_commit"):
        if key in info.get("fingerprint", {}):
            items[key.replace("_", " ")] = info["fingerprint"][key]
    if "cv_roc_auc_mean" in info:
        items["cross-validated ROC-AUC"] = (
            f"{info['cv_roc_auc_mean']} (sd {info.get('cv_roc_auc_std', '')})"
        )
    return ReportSection("Run", tables=[_key_values(items)])


def _discrimination_section(y, p, n_boot: int, seed: int) -> ReportSection:
    intervals = metric_intervals(y, p, n_boot=n_boot, seed=seed)
    return ReportSection(
        "Discrimination",
        paragraphs=[
            f"Point estimates with 95% stratified bootstrap intervals "
            f"({n_boot} replicates, percentile method)."
        ],
        tables=[intervals],
        images=[
            figures.figure_to_base64(figures.roc_figure(y, {"model": p})),
            figures.figure_to_base64(figures.gain_figure(y, {"model": p})),
            figures.figure_to_base64(figures.score_distribution_figure(y, p)),
        ],
    )


def _calibration_section(y, p) -> ReportSection:
    citl = calibration_in_the_large(y, p)
    summary = {**calibration_summary(y, p), **citl}
    paragraphs = [
        "Calibration in the large compares the observed default rate with the "
        "mean PD; the z statistic assumes independent defaults."
    ]
    if citl["p_value"] < 0.01:
        paragraphs.append(
            '<span class="flag">Mean PD differs from the observed default rate.'
            "</span> If the model was fitted with class weights, map PDs to the "
            "portfolio rate with <code>credit-risk score --target-rate</code> "
            "before using them as probabilities."
        )
    table = pd.DataFrame([{k: round(v, 4) for k, v in summary.items()}])
    return ReportSection(
        "Calibration",
        paragraphs=paragraphs,
        tables=[table],
        images=[figures.figure_to_base64(figures.reliability_figure(y, {"model": p}))],
    )


def _decision_section(
    y, p, threshold: float, cost: CostConfig, n_boot: int, seed: int
) -> ReportSection:
    at_cut = metric_intervals(
        y, p, decision_metrics(threshold, cost), n_boot=n_boot, seed=seed
    )
    best = optimal_threshold(y, p, cost)
    lift = lift_gain_table(y, p, 10)[
        ["bin", "count", "events", "event_rate", "cum_gain", "lift"]
    ]
    return ReportSection(
        "Decision",
        paragraphs=[
            f"Outcomes of the rule approve if PD &lt; {threshold:.4f} (stored "
            f"cut-off), with LGD {cost.lgd}, EAD {cost.ead} and margin "
            f"{cost.margin}. The break-even PD under these assumptions is "
            f"{breakeven_pd(cost):.4f}; the empirical profit optimum on this "
            f"sample is {best.threshold:.4f} with approval rate "
            f"{best.approval_rate:.4f}.",
            "Deciles below are ordered from the highest PD.",
        ],
        tables=[at_cut, lift],
        images=[figures.figure_to_base64(figures.profit_figure(y, p, cost))],
    )


def _fairness_section(holdout: pd.DataFrame, y, p, threshold: float) -> ReportSection:
    if "age" not in holdout.columns:
        return ReportSection("Fairness", ["No age column in the sample."])
    report = group_report(y, p, age_band(holdout["age"]), threshold)
    order = [g for g in AGE_LABELS if g in set(report["group"])]
    report = report.set_index("group").loc[order].reset_index()
    flagged = report.loc[report["four_fifths_flag"], "group"].tolist()
    paragraphs = [
        "Approval at the stored cut-off by age band. Disparate impact is relative "
        "to the most approved band; equal opportunity difference compares "
        "approval among applicants who did not default."
    ]
    if flagged:
        paragraphs.append(
            '<span class="flag">Below the four-fifths ratio: '
            f"{html.escape(', '.join(flagged))}.</span> Age is a model input, so "
            "the difference must be supported by the default rates shown."
        )
    return ReportSection("Fairness", paragraphs, [report])


def _stability_section(bundle: ModelBundle, X: pd.DataFrame, p) -> ReportSection:
    ref = bundle.background[bundle.features]
    drift = drift_report(ref, X, bundle.features)
    score = score_psi(bundle.model.predict_proba(ref)[:, 1], p)
    return ReportSection(
        "Stability",
        paragraphs=[
            f"PSI between the training background sample ({len(ref)} rows) and "
            f"this sample. Score PSI {score['psi']:.4f} ({score['status']}). "
            "Values below 0.1 are read as stable and above 0.25 as significant."
        ],
        tables=[drift],
    )


def build_report(
    bundle: ModelBundle,
    holdout: pd.DataFrame,
    cost: CostConfig,
    run_info: dict | None = None,
    n_boot: int = 500,
    seed: int = 0,
    title: str = "Model validation report",
    note: str | None = None,
) -> str:
    """HTML validation report of a bundle on a labeled out-of-sample frame.

    Parameters
    ----------
    bundle : ModelBundle
        Trained model with its features, cut-off and background sample.
    holdout : DataFrame
        Raw labeled applicants not used in training.
    cost : CostConfig
        LGD, EAD and margin for the decision section.
    run_info : dict, optional
        Contents of ``metrics.json``; adds the fingerprint and CV results.
    n_boot : int
        Bootstrap replicates for all intervals.
    seed : int
        Seed of the bootstrap.
    title : str
        Page heading.
    note : str, optional
        Free text shown under the heading, for example the data source.
    """
    X, y, p = score_holdout(bundle, holdout)
    sections = [
        _run_section(bundle, len(y), float(y.mean()), run_info),
        _discrimination_section(y, p, n_boot, seed),
        _calibration_section(y, p),
        _decision_section(y, p, bundle.threshold, cost, n_boot, seed),
        _fairness_section(holdout, y, p, bundle.threshold),
        _stability_section(bundle, X, p),
    ]
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    header = [
        f"<h1>{html.escape(title)}</h1>",
        f'<p class="note">Generated {stamp} by credit-risk {__version__}.</p>',
    ]
    if note:
        header.append(f'<p class="note">{html.escape(note)}</p>')
    body = "\n".join(header + [_section_html(s) for s in sections])
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n"
        f"<body>\n{body}\n</body>\n</html>\n"
    )


def write_report(text: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
