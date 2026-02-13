"""Scoring logic behind the single-applicant Streamlit app.

The app module only draws widgets; everything it shows is computed here, so
the logic is tested without Streamlit installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas import Series

from credit_risk.data.schema import validate_frame
from credit_risk.explain.reason_codes import (
    REASON_TEXT,
    ReasonCode,
    group_attributions,
    reason_codes,
)
from credit_risk.explain.shap_explain import explain
from credit_risk.features.engineering import FEATURE_COLUMNS, add_engineered_features
from credit_risk.llm.client import LLMClient
from credit_risk.llm.notices import NoticeResult, generate_notice
from credit_risk.models.persistence import ModelBundle


@dataclass(frozen=True)
class InputField:
    name: str
    label: str
    minimum: float
    maximum: float
    default: float
    step: float
    integer: bool = False


INPUT_FIELDS = [
    InputField("age", "Age (years)", 18, 100, 45, 1, True),
    InputField("monthly_inc", "Monthly income", 0, 50_000, 5_000, 100),
    InputField("debt_ratio", "Debt payments / income", 0.0, 5.0, 0.35, 0.01),
    InputField("rev_util", "Revolving utilization", 0.0, 2.0, 0.30, 0.01),
    InputField("open_credit", "Open credit lines and loans", 0, 60, 8, 1, True),
    InputField("real_estate", "Real estate loans", 0, 30, 1, 1, True),
    InputField("dependents", "Dependents", 0, 15, 0, 1, True),
    InputField("late_30_59", "Times 30-59 days late", 0, 20, 0, 1, True),
    InputField("late_60_89", "Times 60-89 days late", 0, 20, 0, 1, True),
    InputField("late_90", "Times 90+ days late", 0, 20, 0, 1, True),
]


@dataclass
class ApplicantResult:
    pd: float
    decision: str
    threshold: float
    contributions: Series
    reasons: list[ReasonCode]
    warnings: list[str] = field(default_factory=list)


def default_values(bundle: ModelBundle | None = None) -> dict[str, float]:
    """Field defaults, replaced by background medians where the bundle has them."""
    values = {f.name: float(f.default) for f in INPUT_FIELDS}
    if bundle is None:
        return values
    for f in INPUT_FIELDS:
        if f.name in bundle.background.columns:
            median = float(bundle.background[f.name].median())
            median = min(max(median, f.minimum), f.maximum)
            values[f.name] = float(round(median)) if f.integer else median
    return values


def _frame(values: dict[str, float]) -> pd.DataFrame:
    missing = [f.name for f in INPUT_FIELDS if f.name not in values]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    return pd.DataFrame([{f.name: float(values[f.name]) for f in INPUT_FIELDS}])


def score_applicant(bundle: ModelBundle, values: dict[str, float]) -> ApplicantResult:
    """PD, decision, attributions by reason group and reasons for one applicant.

    Contributions are in log-odds of default relative to the background
    sample, grouped to borrower attributes as in the adverse action codes.
    Reasons are listed only for declines.
    """
    raw = _frame(values)
    report = validate_frame(raw, require_target=False)
    report.raise_for_errors()
    X = add_engineered_features(raw)[bundle.features]
    p = float(bundle.model.predict_proba(X)[:, 1][0])
    attr = explain(bundle.model, X, bundle.background)
    grouped = group_attributions(attr).iloc[0].sort_values(ascending=False)
    decision = "approve" if p < bundle.threshold else "decline"
    reasons = reason_codes(attr)[0] if decision == "decline" else []
    return ApplicantResult(
        pd=p,
        decision=decision,
        threshold=float(bundle.threshold),
        contributions=grouped.rename(lambda c: REASON_TEXT.get(c, c)),
        reasons=reasons,
        warnings=list(report.warnings),
    )


def pd_sensitivity(
    bundle: ModelBundle,
    values: dict[str, float],
    feature: str,
    n_points: int = 25,
) -> pd.DataFrame:
    """PD of this applicant as one input moves over its field range."""
    spec = next((f for f in INPUT_FIELDS if f.name == feature), None)
    if spec is None:
        raise KeyError(f"unknown input '{feature}'")
    grid = np.linspace(spec.minimum, spec.maximum, n_points)
    if spec.integer:
        grid = np.unique(np.round(grid))
    raw = pd.concat([_frame(values)] * len(grid), ignore_index=True)
    raw[feature] = grid
    X = add_engineered_features(raw)[bundle.features]
    return pd.DataFrame({feature: grid, "pd": bundle.model.predict_proba(X)[:, 1]})


def draft_notice(result: ApplicantResult, client: LLMClient) -> NoticeResult | None:
    """Adverse action notice for a decline, validated or replaced by the template."""
    if result.decision != "decline" or not result.reasons:
        return None
    return generate_notice(result.reasons, client)


def demo_bundle(n: int = 5000, seed: int = 0) -> ModelBundle:
    """Logistic model fitted on synthetic data, for running the app without
    the benchmark file."""
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.features.engineering import build_xy
    from credit_risk.models.train import best_f1_threshold, build_pipeline

    X, y = build_xy(make_synthetic(SyntheticSpec(n=n, seed=seed)))
    model = build_pipeline(random_state=seed).fit(X, y)
    threshold = best_f1_threshold(y, model.predict_proba(X)[:, 1])
    return ModelBundle(
        model=model,
        features=list(FEATURE_COLUMNS),
        threshold=threshold,
        background=X.sample(500, random_state=seed),
        metadata={"source": "synthetic demo"},
    )
