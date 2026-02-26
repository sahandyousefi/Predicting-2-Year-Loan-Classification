"""Monitoring job: drift, calibration and discrimination checks in one report.

The job compares a current sample with a reference sample, usually the
holdout of the development run, for one model bundle. Each check has an
amber and a red threshold and receives a status:

- ``green``: within both thresholds;
- ``amber``: beyond the amber threshold, to be reviewed;
- ``red``: beyond the red threshold, to be escalated;
- ``not run``: the data needed are missing, for example outcomes in the
  current sample, which arrive only after the performance window.

The overall status is the worst status of the checks that ran. Calibration
and discrimination checks need at least ``min_outcomes`` defaults and
non-defaults in the current sample, because ECE and AUC from a handful of
defaults are dominated by noise.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from credit_risk.data.schema import FEATURES, TARGET
from credit_risk.evaluation.calibration import (
    expected_calibration_error,
    hosmer_lemeshow,
    reliability_table,
)
from credit_risk.features.engineering import add_engineered_features
from credit_risk.models.persistence import ModelBundle
from credit_risk.monitoring.drift import drift_report, psi

STATUS_ORDER = {"not run": -1, "green": 0, "amber": 1, "red": 2}


@dataclass(frozen=True)
class AlertThresholds:
    """Amber and red limits of each check.

    PSI limits follow the usual reading of 0.1 and 0.25. ECE is judged by its
    excess over the noise floor, the mean ECE of outcomes simulated from the
    PDs themselves, because a perfectly calibrated model on a few thousand
    rows already shows an ECE near 0.02. The ratio of observed to expected
    defaults is checked on both sides; the other limits are upper limits on
    a deterioration.
    """

    input_psi: tuple[float, float] = (0.10, 0.25)
    score_psi: tuple[float, float] = (0.10, 0.25)
    approval_rate_change: tuple[float, float] = (0.05, 0.10)
    ece_excess: tuple[float, float] = (0.01, 0.03)
    oe_ratio_deviation: tuple[float, float] = (0.20, 0.40)
    hl_pvalue: tuple[float, float] = (0.01, 0.001)
    auc_drop: tuple[float, float] = (0.03, 0.05)
    min_outcomes: int = 30

    @classmethod
    def from_yaml(cls, path: str | Path) -> AlertThresholds:
        from credit_risk.validation.config_schema import load_yaml

        raw = load_yaml(path, "monitoring")
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown thresholds: {sorted(unknown)}")
        values: dict[str, Any] = {
            k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()
        }
        return cls(**values)


@dataclass(frozen=True)
class Check:
    name: str
    area: str
    value: float | None
    amber: float
    red: float
    status: str
    detail: str = ""


def grade(value: float, amber: float, red: float, lower_is_worse: bool = False) -> str:
    """Status of ``value`` against two limits."""
    if lower_is_worse:
        return "red" if value <= red else "amber" if value <= amber else "green"
    return "red" if value >= red else "amber" if value >= amber else "green"


@dataclass
class MonitoringReport:
    checks: list[Check]
    drift: pd.DataFrame
    reliability: pd.DataFrame | None
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> str:
        ran = [c.status for c in self.checks if c.status != "not run"]
        return max(ran, key=STATUS_ORDER.__getitem__) if ran else "not run"

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(c) for c in self.checks])

    def to_markdown(self) -> str:
        from credit_risk.evaluation.compare import to_markdown

        lines = [
            "# Monitoring report",
            "",
            f"Overall status: **{self.status}**",
            "",
            " ".join(f"{k}: {v}." for k, v in self.summary.items()),
            "",
            "## Checks",
            "",
            to_markdown(self.table().round(4)),
            "",
            "## Input drift",
            "",
            to_markdown(self.drift.round(4)),
        ]
        if self.reliability is not None:
            lines += ["", "## Reliability, current sample", ""]
            lines.append(to_markdown(self.reliability.round(4)))
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "summary": self.summary,
            "checks": [asdict(c) for c in self.checks],
        }

    def write(self, directory: str | Path) -> Path:
        """Write ``monitoring.md``, ``monitoring.json`` and the drift table."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "monitoring.md").write_text(self.to_markdown())
        (out / "monitoring.json").write_text(
            json.dumps(self.to_dict(), indent=2, default=float)
        )
        self.drift.to_csv(out / "drift.csv", index=False)
        if self.reliability is not None:
            self.reliability.to_csv(out / "reliability.csv", index=False)
        return out / "monitoring.md"


def _not_run(name: str, area: str, limits: tuple[float, float], why: str) -> Check:
    return Check(name, area, None, limits[0], limits[1], "not run", why)


def _enough(y: np.ndarray | None, minimum: int) -> bool:
    return y is not None and min(int(y.sum()), int(len(y) - y.sum())) >= minimum


def _outcomes(frame: pd.DataFrame) -> np.ndarray | None:
    if TARGET not in frame or frame[TARGET].isna().any():
        return None
    return frame[TARGET].to_numpy(dtype=int)


def stability_checks(
    drift: pd.DataFrame,
    p_ref: np.ndarray,
    p_cur: np.ndarray,
    threshold: float,
    t: AlertThresholds,
) -> list[Check]:
    """Input PSI, score PSI and change in the approval rate."""
    top = drift.iloc[0]
    flagged = drift.loc[drift["psi"] >= t.input_psi[0], "feature"].tolist()
    score = psi(p_ref, p_cur)
    change = float(np.mean(p_cur < threshold) - np.mean(p_ref < threshold))
    return [
        Check(
            "max_input_psi",
            "stability",
            float(top["psi"]),
            *t.input_psi,
            grade(float(top["psi"]), *t.input_psi),
            f"above amber: {', '.join(flagged) or 'none'}",
        ),
        Check(
            "score_psi", "stability", score, *t.score_psi, grade(score, *t.score_psi)
        ),
        Check(
            "approval_rate_change",
            "stability",
            change,
            *t.approval_rate_change,
            grade(abs(change), *t.approval_rate_change),
            "current minus reference share approved at the stored cut-off",
        ),
    ]


def ece_noise_floor(p: np.ndarray, n_sim: int = 200, seed: int = 0) -> float:
    """Mean ECE when outcomes are drawn from ``p``, so calibration is perfect."""
    rng = np.random.default_rng(seed)
    sims = [expected_calibration_error(rng.random(len(p)) < p, p) for _ in range(n_sim)]
    return float(np.mean(sims))


def calibration_checks(
    y_cur: np.ndarray | None, p_cur: np.ndarray, t: AlertThresholds
) -> list[Check]:
    """Excess ECE, observed to expected default ratio and Hosmer-Lemeshow test."""
    if y_cur is None or not _enough(y_cur, t.min_outcomes):
        why = f"fewer than {t.min_outcomes} defaults or non-defaults with outcomes"
        return [
            _not_run("ece_excess", "calibration", t.ece_excess, why),
            _not_run("oe_ratio", "calibration", t.oe_ratio_deviation, why),
            _not_run("hosmer_lemeshow_p", "calibration", t.hl_pvalue, why),
        ]
    ece = expected_calibration_error(y_cur, p_cur)
    floor = ece_noise_floor(p_cur)
    excess = ece - floor
    ratio = float(y_cur.mean() / p_cur.mean())
    _, p_value = hosmer_lemeshow(y_cur, p_cur)
    return [
        Check(
            "ece_excess",
            "calibration",
            excess,
            *t.ece_excess,
            grade(excess, *t.ece_excess),
            f"ECE {ece:.4f} against a noise floor of {floor:.4f}",
        ),
        Check(
            "oe_ratio",
            "calibration",
            ratio,
            *t.oe_ratio_deviation,
            grade(abs(ratio - 1.0), *t.oe_ratio_deviation),
            "observed default rate over mean PD; limits apply to the distance from 1",
        ),
        Check(
            "hosmer_lemeshow_p",
            "calibration",
            p_value,
            *t.hl_pvalue,
            grade(p_value, *t.hl_pvalue, lower_is_worse=True),
        ),
    ]


def discrimination_check(
    y_ref: np.ndarray | None,
    p_ref: np.ndarray,
    y_cur: np.ndarray | None,
    p_cur: np.ndarray,
    t: AlertThresholds,
) -> Check:
    """Fall in ROC-AUC from the reference to the current sample."""
    if (
        y_ref is None
        or y_cur is None
        or not (_enough(y_ref, t.min_outcomes) and _enough(y_cur, t.min_outcomes))
    ):
        why = "outcomes missing or too few in one of the samples"
        return _not_run("auc_drop", "discrimination", t.auc_drop, why)
    auc_ref, auc_cur = roc_auc_score(y_ref, p_ref), roc_auc_score(y_cur, p_cur)
    drop = float(auc_ref - auc_cur)
    return Check(
        "auc_drop",
        "discrimination",
        drop,
        *t.auc_drop,
        grade(drop, *t.auc_drop),
        f"reference {auc_ref:.4f}, current {auc_cur:.4f}",
    )


def run_monitoring(
    bundle: ModelBundle,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    thresholds: AlertThresholds | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> MonitoringReport:
    """Run every check for one bundle on a reference and a current sample."""
    t = thresholds or AlertThresholds()

    def score(frame: pd.DataFrame) -> np.ndarray:
        X = add_engineered_features(frame)[bundle.features]
        return bundle.model.predict_proba(X)[:, 1]

    p_ref, p_cur = score(reference), score(current)
    y_ref, y_cur = _outcomes(reference), _outcomes(current)
    drift = drift_report(reference, current, FEATURES)
    checks = stability_checks(drift, p_ref, p_cur, bundle.threshold, t)
    checks += calibration_checks(y_cur, p_cur, t)
    checks.append(discrimination_check(y_ref, p_ref, y_cur, p_cur, t))
    reliability = None
    if y_cur is not None and _enough(y_cur, t.min_outcomes):
        reliability = reliability_table(y_cur, p_cur)
    summary = {
        "run at": clock().strftime("%Y-%m-%d %H:%M UTC"),
        "reference rows": len(reference),
        "current rows": len(current),
        "current outcomes": "yes" if y_cur is not None else "no",
        "cut-off": round(float(bundle.threshold), 4),
        "package": bundle.package_version,
    }
    return MonitoringReport(checks, drift, reliability, summary)
