import pandas as pd
import pytest

from credit_risk.explain.reason_codes import (
    FEATURE_GROUP,
    REASON_TEXT,
    group_attributions,
    reason_codes,
)
from credit_risk.explain.shap_explain import Attribution, explain
from credit_risk.features.engineering import FEATURE_COLUMNS, build_xy
from credit_risk.models.registry import build_model


def test_every_feature_has_a_reason_group():
    assert set(FEATURE_COLUMNS) <= set(FEATURE_GROUP)
    assert set(FEATURE_GROUP.values()) <= set(REASON_TEXT)


def test_features_are_reported_under_the_attribute_they_measure():
    members: dict[str, set[str]] = {}
    for feature, code in FEATURE_GROUP.items():
        members.setdefault(code, set()).add(feature)
    assert members == {
        "DELINQ": {"late_30_59", "late_60_89", "late_90", "late_severity"},
        "UTIL": {"rev_util", "log_rev_util"},
        "DEBT": {"debt_ratio", "log_debt_ratio", "debt_per_dependent"},
        "INCOME": {"monthly_inc", "log_monthly_inc", "inc_per_dependent"},
        "EXPOSURE": {"credit_to_income", "open_credit", "real_estate"},
        "HISTORY": {"age"},
        "HOUSEHOLD": {"dependents"},
    }


@pytest.mark.parametrize(
    ("code", "phrase"),
    [
        ("DELINQ", "past due"),
        ("UTIL", "revolving balances"),
        ("DEBT", "debt obligations"),
        ("INCOME", "income is insufficient"),
        ("EXPOSURE", "open credit accounts"),
        ("HISTORY", "credit history"),
        ("HOUSEHOLD", "household obligations"),
    ],
)
def test_reason_text_names_the_attribute_of_its_code(code, phrase):
    assert phrase in REASON_TEXT[code].lower()


def test_at_most_four_reasons_with_a_reported_contribution_above_zero():
    values = pd.DataFrame(
        {
            "late_90": [0.5, 0.12346],
            "rev_util": [0.4, 0.00004],
            "debt_ratio": [0.3, 0.0],
            "monthly_inc": [0.2, 0.0],
            "open_credit": [0.1, -0.2],
        }
    )
    many, few = reason_codes(Attribution(values, 0.0))
    assert [r.code for r in many] == ["DELINQ", "UTIL", "DEBT", "INCOME"]
    assert [(r.code, r.contribution) for r in few] == [("DELINQ", 0.1235)]


def test_grouping_preserves_total():
    values = pd.DataFrame({"late_90": [0.5], "late_severity": [0.2], "age": [-0.1]})
    grouped = group_attributions(Attribution(values, 0.0))
    assert grouped.loc[0, "DELINQ"] == 0.7
    assert grouped.sum(axis=1).iloc[0] == values.sum(axis=1).iloc[0]


def test_reasons_are_positive_and_ordered(credit_df):
    X, y = build_xy(credit_df)
    model = build_model("logistic").fit(X, y)
    attr = explain(model, X.iloc[:100], background=X)
    for reasons in reason_codes(attr, max_reasons=4):
        assert len(reasons) <= 4
        contribs = [r.contribution for r in reasons]
        assert all(c > 0 for c in contribs)
        assert contribs == sorted(contribs, reverse=True)


def test_high_risk_applicant_cites_delinquency(credit_df):
    X, y = build_xy(credit_df)
    model = build_model("logistic").fit(X, y)
    risky = X.iloc[[0]].copy()
    risky["late_severity"] = X["late_severity"].max()
    codes = [r.code for r in reason_codes(explain(model, risky, X))[0]]
    assert codes[0] == "DELINQ"


def test_ties_are_ordered_by_code_and_row_results_match_single_rows():
    values = pd.DataFrame(
        {
            "rev_util": [0.3, 0.1],
            "monthly_inc": [0.3, 0.2],
            "dependents": [0.3, -0.1],
            "age": [0.1, 0.4],
        }
    )
    attr = Attribution(values, 0.0)
    both = reason_codes(attr, max_reasons=2)
    assert [r.code for r in both[0]] == ["HOUSEHOLD", "INCOME"]
    assert [r.code for r in both[1]] == ["HISTORY", "INCOME"]
    for i in range(2):
        single = reason_codes(Attribution(values.iloc[[i]], 0.0), max_reasons=2)
        assert single[0] == both[i]
    assert all(isinstance(r.contribution, float) for rs in both for r in rs)
