"""Model validation checklist generated from a training run.

The checklist follows the three elements of model validation in the US
supervisory guidance on model risk management (SR 11-7): conceptual
soundness, outcomes analysis and ongoing monitoring. Every item is computed
from the saved model bundle and data rather than asserted, and writes the
table or report it was judged on, so a reviewer can follow each status to
its evidence.

Statuses are ``pass``, ``warn``, ``fail`` and ``not run``. A ``warn`` asks for
a reviewer's judgment; a ``fail`` means a threshold set in
:class:`ChecklistThresholds` was breached.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.data.schema import FEATURES, TARGET, validate_frame
from credit_risk.evaluation.calibration import (
    expected_calibration_error,
    hosmer_lemeshow,
)
from credit_risk.evaluation.delong import auc_confidence_interval
from credit_risk.explain.pdp import ice_curves, partial_dependence
from credit_risk.features.engineering import add_engineered_features, build_xy
from credit_risk.models.monotonic import EXPECTED_DIRECTION
from credit_risk.models.persistence import ModelBundle
from credit_risk.monitoring.drift import drift_report, psi
from credit_risk.monitoring.tracking import data_hash
from credit_risk.portfolio.master_scale import geometric_scale, grade_report
from credit_risk.validation.collinearity import audit_collinearity
from credit_risk.validation.leakage import audit_leakage

SECTIONS = ("Conceptual soundness", "Outcomes analysis", "Ongoing monitoring")
_ORDER = {"pass": 0, "not run": 0, "warn": 1, "fail": 2}


@dataclass(frozen=True)
class ChecklistThresholds:
    """Limits that turn a measured value into a status."""

    min_auc: float = 0.65
    max_auc_gap: float = 0.03
    min_hl_pvalue: float = 0.05
    max_ece: float = 0.05
    psi_warn: float = 0.1
    psi_fail: float = 0.25
    direction_tolerance: float = 0.005
    test_size: float = 0.2
    seed: int = 42


@dataclass
class Item:
    """One checklist line with the file that supports it."""

    section: str
    code: str
    check: str
    status: str
    result: str
    evidence: str | None = None


@dataclass
class Checklist:
    items: list[Item]
    evidence: dict[str, str] = field(default_factory=dict)

    @property
    def status(self) -> str:
        worst = max((_ORDER[i.status] for i in self.items), default=0)
        return {0: "pass", 1: "warn", 2: "fail"}[worst]

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in ("pass", "warn", "fail", "not run")}
        for item in self.items:
            out[item.status] += 1
        return out

    def to_markdown(self) -> str:
        c = self.counts()
        lines = [
            "# Model validation checklist",
            "",
            f"Overall status: **{self.status}**. {c['pass']} pass, {c['warn']} warn, "
            f"{c['fail']} fail, {c['not run']} not run.",
        ]
        for section in SECTIONS:
            lines += ["", f"## {section}", ""]
            lines += ["| Item | Check | Status | Result | Evidence |"]
            lines += ["|---|---|---|---|---|"]
            for i in (x for x in self.items if x.section == section):
                link = f"[{i.evidence}]({i.evidence})" if i.evidence else ""
                lines.append(
                    f"| {i.code} | {i.check} | {i.status} | {i.result} | {link} |"
                )
        return "\n".join(lines) + "\n"

    def write(self, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, text in self.evidence.items():
            (out / name).write_text(text)
        (out / "checklist.json").write_text(
            json.dumps([asdict(i) for i in self.items], indent=2)
        )
        path = out / "checklist.md"
        path.write_text(self.to_markdown())
        return path


def _band(value: float, warn: float, fail: float) -> str:
    if value >= fail:
        return "fail"
    return "warn" if value >= warn else "pass"


def _scorer(bundle: ModelBundle) -> Callable[[pd.DataFrame], np.ndarray]:
    def score(raw: pd.DataFrame) -> np.ndarray:
        X = add_engineered_features(raw)[bundle.features]
        return bundle.model.predict_proba(X)[:, 1]

    return score


def _data_items(dev: pd.DataFrame, t: ChecklistThresholds, ev: dict) -> list[Item]:
    section = SECTIONS[0]
    report = validate_frame(dev)
    ev["data_validation.md"] = "# Schema validation\n\n" + "\n".join(
        [f"- ERROR {e}" for e in report.errors]
        + [f"- WARNING {w}" for w in report.warnings]
        or ["- No errors or warnings."]
    )
    status = "fail" if report.errors else ("warn" if report.warnings else "pass")
    items = [
        Item(
            section,
            "CS-1",
            "Development data meet the schema",
            status,
            f"{len(report.errors)} errors, {len(report.warnings)} warnings",
            "data_validation.md",
        )
    ]
    leak = audit_leakage(dev, TARGET, test_size=t.test_size, seed=t.seed)
    ev["leakage_audit.md"] = leak.to_markdown()
    items.append(
        Item(
            section,
            "CS-2",
            "No target proxies, post-outcome fields or shared rows",
            "pass" if leak.ok else "fail",
            f"{len(leak.findings)} findings",
            "leakage_audit.md",
        )
    )
    X, y = build_xy(dev)
    coll = audit_collinearity(X, y)
    ev["collinearity.md"] = coll.to_markdown()
    wrong = int((~coll.signs["sign_ok"]).sum())
    high = int((coll.vif["vif"] >= 10).sum())
    items.append(
        Item(
            section,
            "CS-3",
            "Inputs are not redundant and coefficient signs are as expected",
            "pass" if coll.ok else "warn",
            f"VIF >= 10: {high}, clusters: {len(coll.clusters)}, "
            f"signs against expectation: {wrong}",
            "collinearity.md",
        )
    )
    return items


def _direction_item(
    bundle: ModelBundle, raw: pd.DataFrame, t: ChecklistThresholds, ev: dict
) -> Item:
    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        return add_engineered_features(frame)[bundle.features]

    rows = []
    for feature in FEATURES:
        direction = EXPECTED_DIRECTION.get(feature, 0)
        if direction == 0 or raw[feature].nunique() < 2:
            continue
        ice = ice_curves(bundle.model, raw, feature, transform=transform, seed=t.seed)
        curve = partial_dependence(ice).to_numpy()
        steps = np.diff(curve)
        adverse = float(np.clip(-direction * steps, 0, None).max(initial=0.0))
        rows.append(
            {
                "feature": feature,
                "expected": direction,
                "pd_change": float(curve[-1] - curve[0]),
                "max_adverse_step": adverse,
                "violation": adverse > t.direction_tolerance,
            }
        )
    table = pd.DataFrame(rows)
    ev["directions.csv"] = table.to_csv(index=False)
    bad = table.loc[table["violation"], "feature"].tolist()
    return Item(
        SECTIONS[0],
        "CS-4",
        "Partial dependence follows the expected direction of risk",
        "warn" if bad else "pass",
        f"against expectation: {', '.join(bad)}" if bad else "all monotone",
        "directions.csv",
    )


def _outcome_items(
    bundle: ModelBundle,
    holdout: pd.DataFrame,
    pd_hat: np.ndarray,
    t: ChecklistThresholds,
    ev: dict,
) -> list[Item]:
    section = SECTIONS[1]
    y = holdout[TARGET].astype(int).to_numpy()
    auc, low, high = auc_confidence_interval(y, pd_hat)
    status = "pass" if low >= t.min_auc else ("warn" if auc >= t.min_auc else "fail")
    disc = {"roc_auc": auc, "ci_low": low, "ci_high": high, "n": int(len(y))}
    cv_auc = bundle.metadata.get("cv_roc_auc_mean")
    if cv_auc is not None:
        disc["cv_roc_auc_mean"] = float(cv_auc)
    ev["discrimination.json"] = json.dumps(disc, indent=2)
    items = [
        Item(
            section,
            "OA-1",
            f"Holdout AUC interval above {t.min_auc:g}",
            status,
            f"AUC {auc:.3f} (95% CI {low:.3f} to {high:.3f})",
            "discrimination.json",
        )
    ]
    if cv_auc is None:
        items.append(
            Item(section, "OA-2", "No overfitting", "not run", "no CV AUC in run")
        )
    else:
        gap = float(cv_auc) - auc
        items.append(
            Item(
                section,
                "OA-2",
                "No overfitting",
                "pass" if gap <= t.max_auc_gap else "warn",
                f"CV AUC {float(cv_auc):.3f}, holdout {auc:.3f}, gap {gap:+.3f}",
                "discrimination.json",
            )
        )

    hl_stat, hl_p = hosmer_lemeshow(y, pd_hat)
    ece = expected_calibration_error(y, pd_hat)
    ev["calibration.json"] = json.dumps(
        {
            "mean_pd": float(pd_hat.mean()),
            "default_rate": float(y.mean()),
            "hosmer_lemeshow": float(hl_stat),
            "hosmer_lemeshow_p": float(hl_p),
            "ece": float(ece),
        },
        indent=2,
    )
    ok = hl_p >= t.min_hl_pvalue and ece <= t.max_ece
    items.append(
        Item(
            section,
            "OA-3",
            "PDs are calibrated on the holdout",
            "pass" if ok else "warn",
            f"mean PD {pd_hat.mean():.3f} vs rate {y.mean():.3f}, "
            f"HL p {hl_p:.3f}, ECE {ece:.3f}",
            "calibration.json",
        )
    )

    grades = grade_report(y, pd_hat, geometric_scale())
    ev["grades.csv"] = grades.to_csv(index=False)
    used = grades[grades["n"] > 0]
    rejected = used.loc[used["reject_binomial"], "grade"].tolist()
    items.append(
        Item(
            section,
            "OA-4",
            "No rating grade underestimates its default rate",
            "warn" if rejected else "pass",
            f"rejected at 5%: {', '.join(rejected)}"
            if rejected
            else f"{len(used)} grades, none rejected",
            "grades.csv",
        )
    )
    return items


def _monitoring_items(
    bundle: ModelBundle,
    dev: pd.DataFrame,
    current: pd.DataFrame,
    label: str,
    score: Callable[[pd.DataFrame], np.ndarray],
    t: ChecklistThresholds,
    ev: dict,
    run_info: dict[str, Any] | None,
) -> list[Item]:
    section = SECTIONS[2]
    value = psi(score(dev), score(current))
    ev["score_psi.json"] = json.dumps({"psi": value, "against": label}, indent=2)
    items = [
        Item(
            section,
            "OM-1",
            f"Score distribution is stable ({label})",
            _band(value, t.psi_warn, t.psi_fail),
            f"PSI {value:.3f}",
            "score_psi.json",
        )
    ]
    drift = drift_report(dev, current, FEATURES)
    ev["input_psi.csv"] = drift.to_csv(index=False)
    top = drift.iloc[0]
    items.append(
        Item(
            section,
            "OM-2",
            f"Input distributions are stable ({label})",
            _band(float(top["psi"]), t.psi_warn, t.psi_fail),
            f"largest PSI {top['psi']:.3f} ({top['feature']})",
            "input_psi.csv",
        )
    )
    fingerprint = (run_info or {}).get("fingerprint")
    if not fingerprint:
        items.append(
            Item(section, "OM-3", "Run is reproducible", "not run", "no metrics.json")
        )
    else:
        same = fingerprint.get("data_hash") == data_hash(dev)
        commit = fingerprint.get("git_commit")
        ev["fingerprint.json"] = json.dumps(fingerprint, indent=2)
        result = "data hash matches" if same else "data hash differs from the run"
        result += f", commit {commit[:7]}" if commit else ", no commit recorded"
        items.append(
            Item(
                section,
                "OM-3",
                "Run is reproducible",
                "pass" if same and commit else "warn",
                result,
                "fingerprint.json",
            )
        )
    return items


def build_checklist(
    bundle: ModelBundle,
    development: pd.DataFrame,
    holdout: pd.DataFrame,
    scoring: pd.DataFrame | None = None,
    run_info: dict[str, Any] | None = None,
    thresholds: ChecklistThresholds | None = None,
) -> Checklist:
    """Run every check and collect the evidence files.

    Parameters
    ----------
    bundle : ModelBundle
        Saved model with its feature list and metadata.
    development : DataFrame
        Raw development sample with the target, as used for training.
    holdout : DataFrame
        Raw held-out rows with the target, written by ``credit-risk train``.
    scoring : DataFrame, optional
        Recent applications without outcomes. When missing, stability is
        measured on the holdout, which only confirms the split was random.
    run_info : dict, optional
        Contents of ``metrics.json`` from the training run.
    thresholds : ChecklistThresholds, optional
        Limits for each status.
    """
    t = thresholds or ChecklistThresholds()
    ev: dict[str, str] = {}
    score = _scorer(bundle)
    pd_hat = score(holdout)
    items = _data_items(development, t, ev)
    items.append(_direction_item(bundle, holdout, t, ev))
    items += _outcome_items(bundle, holdout, pd_hat, t, ev)
    current, label = (
        (scoring, "scoring sample") if scoring is not None else (holdout, "holdout")
    )
    items += _monitoring_items(
        bundle, development, current, label, score, t, ev, run_info
    )
    return Checklist(items, ev)
