import json

import numpy as np
import pandas as pd
import pytest

from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.features.engineering import (
    FEATURE_COLUMNS,
    add_engineered_features,
    build_xy,
)
from credit_risk.models.train import best_f1_threshold, build_pipeline, evaluate, run


def make_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    return make_synthetic(SyntheticSpec(n=n, seed=seed))


def test_engineered_columns_present():
    out = add_engineered_features(make_frame(50))
    assert set(FEATURE_COLUMNS).issubset(out.columns)


def test_late_severity_weights():
    df = make_frame(5)
    df[["late_30_59", "late_60_89", "late_90"]] = [[1, 1, 1]] * 5
    assert (add_engineered_features(df)["late_severity"] == 6).all()


def test_no_infinite_values():
    df = make_frame(50)
    df.loc[0, ["monthly_inc", "dependents"]] = [0, 0]
    X, _ = build_xy(df)
    assert np.isfinite(X.to_numpy()).all()


def test_missing_column_raises():
    with pytest.raises(ValueError):
        add_engineered_features(make_frame(10).drop(columns=["late_90"]))


def test_input_not_mutated():
    df = make_frame(20)
    before = df.copy()
    add_engineered_features(df)
    pd.testing.assert_frame_equal(df, before)


def test_pipeline_and_threshold():
    X, y = build_xy(make_frame())
    pipe = build_pipeline().fit(X, y)
    prob = pipe.predict_proba(X)[:, 1]
    t = best_f1_threshold(y, prob)
    assert 0 < t < 1
    assert evaluate(y, prob, t)["roc_auc"] > 0.6


def test_run_writes_metrics(tmp_path):
    csv = tmp_path / "data.csv"
    make_frame(600).to_csv(csv, index=False)
    report = run(str(csv), output_dir=str(tmp_path / "artifacts"))
    saved = json.loads((tmp_path / "artifacts" / "metrics.json").read_text())
    assert saved["cv_roc_auc_mean"] == report["cv_roc_auc_mean"]
    assert len(saved["coefficients"]) == len(FEATURE_COLUMNS)
    auc = saved["test_intervals"]["roc_auc"]
    assert auc["ci_low"] <= auc["estimate"] <= auc["ci_high"]


def test_make_logistic_l1_produces_sparse_coefficients():
    import warnings

    from credit_risk.models.linear import make_logistic

    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 6))
    y = (X[:, 0] > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = make_logistic(C=0.05, l1_ratio=1.0).fit(X, y)
    assert (model.coef_[0, 1:] == 0).sum() >= 3


def test_make_logistic_rejects_bad_ratio():
    from credit_risk.models.linear import make_logistic

    with pytest.raises(ValueError):
        make_logistic(l1_ratio=1.5)


def test_logistic_pipeline_is_reproducible(credit_df):
    X, y = build_xy(credit_df)
    a = build_pipeline().fit(X, y).predict_proba(X)[:, 1]
    b = build_pipeline().fit(X, y).predict_proba(X)[:, 1]
    np.testing.assert_array_equal(a, b)
