import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.schema import TARGET
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.validation.leakage import (
    audit_leakage,
    feature_auc_screen,
    label_conflicts,
    post_outcome_columns,
    sample_overlap,
)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_synthetic(SyntheticSpec(n=3000, seed=3))


def test_clean_synthetic_sample_has_no_findings(frame):
    audit = audit_leakage(frame, TARGET)
    assert audit.ok, audit.findings
    assert audit.feature_auc["auc"].between(0.5, 0.9).all()
    assert audit.overlap["exact_duplicates"] == 0


def test_auc_screen_flags_a_target_proxy_and_orients_direction(frame):
    rng = np.random.default_rng(0)
    X = frame.drop(columns=[TARGET]).copy()
    X["days_past_due_now"] = frame[TARGET] * 30 + rng.normal(0, 3, len(frame))
    X.loc[X.sample(frac=0.2, random_state=0).index, "days_past_due_now"] = np.nan
    table = feature_auc_screen(X, frame[TARGET]).set_index("feature")
    assert table.loc["days_past_due_now", "flagged"]
    assert table.loc["days_past_due_now", "missing_rate"] == pytest.approx(0.2)
    assert table.loc["age", "direction"] == -1
    assert table.loc["rev_util", "direction"] == 1
    assert table["flagged"].sum() == 1


def test_constant_column_scores_one_half():
    X = pd.DataFrame({"c": np.ones(10)})
    y = pd.Series([0, 1] * 5)
    assert feature_auc_screen(X, y)["auc"].iloc[0] == 0.5


def test_name_screen():
    columns = ["age", "chargeoff_amount", "Recoveries", "loan_status", TARGET]
    assert post_outcome_columns(columns, TARGET) == [
        "chargeoff_amount",
        "Recoveries",
        "loan_status",
    ]


def test_overlap_counts_exact_and_near_copies(frame):
    X = frame.drop(columns=[TARGET])
    train, test = X.iloc[:2000], X.iloc[2000:].copy()
    test.iloc[:30] = train.iloc[:30].to_numpy()
    near = train.iloc[30:50].copy()
    near["rev_util"] += 1e-4
    test.iloc[30:50] = near.to_numpy()
    result = sample_overlap(train, test)
    assert result["exact_duplicates"] == 30
    assert result["near_duplicates"] == 20
    assert result["exact_share"] == pytest.approx(30 / len(test))


def test_label_conflicts_counts_both_sides():
    X = pd.DataFrame({"a": [1.0, 1.0, 2.0, 3.0, 3.0], "b": [0.0, 0.0, 1.0, 5.0, 5.0]})
    y = pd.Series([0, 1, 0, 1, 1])
    assert label_conflicts(X, y) == 2


def test_audit_reports_planted_problems(frame):
    df = frame.copy()
    df.insert(0, "collection_flag", df[TARGET])
    df = pd.concat([df, df.iloc[:300]], ignore_index=True)
    audit = audit_leakage(df, TARGET)
    text = " ".join(audit.findings)
    assert "collection_flag alone reaches AUC 1.000" in text
    assert "collection_flag looks like a post-outcome field" in text
    assert "exact copies of training rows" in text
    assert audit.overlap["exact_duplicates"] > 0
    assert "| collection_flag | 1.000 | +1 |" in audit.to_markdown()


def test_cli_writes_report_and_fails_on_finding(frame, tmp_path):
    path = tmp_path / "data.csv"
    out = tmp_path / "audit.md"
    frame.to_csv(path, index=False)
    assert main(["leakage-audit", "--data", str(path), "--output", str(out)]) == 0
    assert out.read_text().startswith("# Leakage and integrity audit")
    args = ["leakage-audit", "--data", str(path), "--auc-threshold", "0.55"]
    assert main(args + ["--fail-on-finding"]) == 1
