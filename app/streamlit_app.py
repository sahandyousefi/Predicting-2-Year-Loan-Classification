"""Single-applicant scoring and explanation.

Run with ``streamlit run app/streamlit_app.py``. The model is read from
``CREDIT_RISK_MODEL`` (default ``artifacts/model.joblib``); without a saved
model the app can fit a demonstration model on synthetic data.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from credit_risk.llm.client import get_client
from credit_risk.models.persistence import ModelBundle, load_bundle
from credit_risk.serving.app_logic import (
    INPUT_FIELDS,
    default_values,
    demo_bundle,
    draft_notice,
    pd_sensitivity,
    score_applicant,
)

st.set_page_config(page_title="Credit risk scoring", layout="wide")


@st.cache_resource
def _load(path: str) -> ModelBundle:
    return load_bundle(path)


@st.cache_resource
def _demo() -> ModelBundle:
    return demo_bundle()


def _bundle() -> ModelBundle | None:
    path = os.environ.get("CREDIT_RISK_MODEL", "artifacts/model.joblib")
    if Path(path).exists():
        st.sidebar.caption(f"Model: {path}")
        return _load(path)
    st.sidebar.warning(f"No model at {path}.")
    if st.sidebar.checkbox("Use a demonstration model fitted on synthetic data"):
        return _demo()
    return None


def _inputs(defaults: dict[str, float]) -> dict[str, float]:
    values = {}
    columns = st.columns(2)
    for i, spec in enumerate(INPUT_FIELDS):
        with columns[i % 2]:
            if spec.integer:
                values[spec.name] = st.number_input(
                    spec.label,
                    min_value=int(spec.minimum),
                    max_value=int(spec.maximum),
                    value=int(defaults[spec.name]),
                    step=int(spec.step),
                    key=spec.name,
                )
            else:
                values[spec.name] = st.number_input(
                    spec.label,
                    min_value=float(spec.minimum),
                    max_value=float(spec.maximum),
                    value=float(defaults[spec.name]),
                    step=float(spec.step),
                    key=spec.name,
                )
    return values


st.title("Two-year delinquency: single applicant")
bundle = _bundle()
if bundle is None:
    st.info("Train a model with `credit-risk train` or enable the demonstration model.")
    st.stop()

left, right = st.columns([1, 1])
with left:
    st.subheader("Applicant")
    values = _inputs(default_values(bundle))

result = score_applicant(bundle, values)
with right:
    st.subheader("Decision")
    st.metric("Probability of default", f"{result.pd:.3f}")
    st.metric("Decision", result.decision, help=f"cut-off {result.threshold:.3f}")
    for warning in result.warnings:
        st.warning(warning)
    st.caption("Contribution to the log-odds of default, relative to the average")
    st.bar_chart(result.contributions.rename("log-odds contribution"))
    if result.reasons:
        st.subheader("Principal reasons")
        st.table(
            [
                {
                    "code": r.code,
                    "reason": r.description,
                    "contribution": r.contribution,
                }
                for r in result.reasons
            ]
        )

st.subheader("Sensitivity")
feature = st.selectbox(
    "Input", [f.name for f in INPUT_FIELDS], index=3, key="sensitivity"
)
curve = pd_sensitivity(bundle, values, feature)
st.line_chart(curve.set_index(feature))

if result.decision == "decline":
    st.subheader("Adverse action notice")
    st.caption(
        "Drafted by the provider in LLM_PROVIDER and accepted only if it cites "
        "exactly the reasons above; otherwise the template notice is shown."
    )
    if st.button("Draft notice"):
        notice = draft_notice(result, get_client())
        if notice.fallback_used:
            st.caption("Template notice used: " + "; ".join(notice.errors))
        st.json(notice.notice)
