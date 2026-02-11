from pathlib import Path

import numpy as np
import pytest

from credit_risk.llm.client import MockLLM
from credit_risk.llm.prompt_report import echo_notice_responder
from credit_risk.models.persistence import save_bundle
from credit_risk.serving.app_logic import (
    INPUT_FIELDS,
    default_values,
    demo_bundle,
    draft_notice,
    pd_sensitivity,
    score_applicant,
)

RISKY = {
    "age": 23,
    "monthly_inc": 1800,
    "debt_ratio": 1.2,
    "rev_util": 1.1,
    "open_credit": 14,
    "real_estate": 0,
    "dependents": 3,
    "late_30_59": 4,
    "late_60_89": 2,
    "late_90": 3,
}


@pytest.fixture(scope="module")
def bundle():
    return demo_bundle(n=2000, seed=1)


def test_defaults_are_within_field_ranges(bundle):
    values = default_values(bundle)
    for f in INPUT_FIELDS:
        assert f.minimum <= values[f.name] <= f.maximum
    assert values["age"] == round(values["age"])


def test_score_matches_model(bundle):
    result = score_applicant(bundle, default_values(bundle))
    assert 0 < result.pd < 1
    assert result.decision in {"approve", "decline"}
    assert result.threshold == pytest.approx(bundle.threshold)


def test_contributions_add_to_log_odds(bundle):
    values = default_values(bundle)
    base = score_applicant(bundle, values)
    from credit_risk.explain.shap_explain import explain
    from credit_risk.features.engineering import add_engineered_features
    from credit_risk.serving.app_logic import _frame

    X = add_engineered_features(_frame(values))[bundle.features]
    attr = explain(bundle.model, X, bundle.background)
    logit = np.log(base.pd / (1 - base.pd))
    assert attr.base_value + base.contributions.sum() == pytest.approx(logit, abs=1e-6)


def test_risky_applicant_is_declined_with_reasons(bundle):
    result = score_applicant(bundle, RISKY)
    assert result.decision == "decline"
    assert 1 <= len(result.reasons) <= 4
    assert "DELINQ" in [r.code for r in result.reasons]


def test_missing_input_is_rejected(bundle):
    values = dict(RISKY)
    values.pop("age")
    with pytest.raises(ValueError, match="age"):
        score_applicant(bundle, values)


def test_sensitivity_increases_with_delinquency(bundle):
    curve = pd_sensitivity(bundle, default_values(bundle), "late_90", n_points=5)
    assert curve["late_90"].tolist() == [0, 5, 10, 15, 20]
    assert curve["pd"].is_monotonic_increasing


def test_notice_only_for_declines(bundle):
    client = MockLLM(echo_notice_responder)
    declined = score_applicant(bundle, RISKY)
    notice = draft_notice(declined, client)
    assert notice.valid and not notice.fallback_used
    codes = [r["code"] for r in notice.notice["reasons"]]
    assert codes == [r.code for r in declined.reasons]
    safe = {**RISKY, "age": 60, "monthly_inc": 9000, "debt_ratio": 0.1}
    safe.update(rev_util=0.05, dependents=0, late_30_59=0, late_60_89=0, late_90=0)
    approved = score_applicant(bundle, safe)
    assert approved.decision == "approve" and approved.reasons == []
    assert draft_notice(approved, client) is None


def test_streamlit_app_renders(bundle, tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    path = save_bundle(bundle, tmp_path / "model.joblib")
    monkeypatch.setenv("CREDIT_RISK_MODEL", str(path))
    script = Path(__file__).parents[1] / "app" / "streamlit_app.py"
    app = testing.AppTest.from_file(str(script), default_timeout=60).run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert labels == ["Probability of default", "Decision"]
    app.number_input(key="late_90").set_value(5).run()
    assert app.metric[1].value == "decline"
