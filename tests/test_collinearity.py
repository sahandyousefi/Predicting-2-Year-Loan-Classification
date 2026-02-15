import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.features.engineering import build_xy
from credit_risk.validation.collinearity import (
    audit_collinearity,
    coefficient_signs,
    correlation_clusters,
    variance_inflation,
)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_synthetic(SyntheticSpec(n=2000, seed=5))


@pytest.fixture
def independent() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(2000, 3)), columns=["a", "b", "c"])


def test_independent_inputs_have_vif_near_one(independent):
    table = variance_inflation(independent)
    assert table["vif"].between(1.0, 1.02).all()
    assert correlation_clusters(independent) == []


def test_vif_matches_the_auxiliary_regression(independent):
    X = independent.copy()
    rng = np.random.default_rng(1)
    X["d"] = X["a"] + 0.5 * X["b"] + rng.normal(0, 0.5, len(X))
    table = variance_inflation(X).set_index("feature")
    expected_r2 = 1.25 / 1.5
    assert table.loc["d", "r_squared"] == pytest.approx(expected_r2, abs=0.02)
    assert table.loc["d", "vif"] == pytest.approx(6.0, rel=0.1)


def test_exact_linear_combination_has_infinite_vif(independent):
    X = independent.assign(d=lambda f: f["a"] - 2 * f["c"], e=1.0)
    table = variance_inflation(X).set_index("feature")
    assert np.isinf(table.loc["d", "vif"])
    assert "e" not in table.index


def test_clusters_group_monotone_transforms(frame):
    X, _ = build_xy(frame)
    clusters = correlation_clusters(X, threshold=0.8)
    assert ["debt_ratio", "log_debt_ratio"] in clusters
    assert ["log_rev_util", "rev_util"] in clusters
    assert not any("age" in group for group in clusters)


def test_sign_check_flags_a_contradiction(independent):
    rng = np.random.default_rng(2)
    logit = 1.0 * independent["a"] - 1.0 * independent["b"]
    y = pd.Series((rng.random(len(logit)) < 1 / (1 + np.exp(-logit))).astype(int))
    table = coefficient_signs(independent, y, expected={"a": 1, "b": 1}).set_index(
        "feature"
    )
    assert table.loc["a", "sign_ok"]
    assert not table.loc["b", "sign_ok"]
    assert table.loc["c", "sign_ok"]
    assert not table.loc[["a", "b"], "flipped"].any()


def test_suppressor_variable_is_reported_as_flipped():
    rng = np.random.default_rng(3)
    n = 4000
    signal = rng.normal(size=n)
    noise = rng.normal(size=n)
    X = pd.DataFrame({"x1": signal + noise, "x2": noise + 0.3 * signal})
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-2 * signal))).astype(int))
    table = coefficient_signs(X, y, expected={}).set_index("feature")
    assert table.loc["x2", "univariate"] == 1
    assert table.loc["x2", "coefficient"] < 0
    assert table.loc["x2", "flipped"]
    assert not table.loc["x1", "flipped"]


def test_audit_on_engineered_features(frame):
    X, y = build_xy(frame)
    audit = audit_collinearity(X, y)
    assert not audit.ok
    assert any("rev_util has VIF" in f for f in audit.findings)
    text = audit.to_markdown()
    assert text.startswith("# Multicollinearity diagnostics")
    assert "| age |" in text


def test_cli_fails_on_finding(frame, tmp_path):
    path = tmp_path / "data.csv"
    out = tmp_path / "collinearity.md"
    frame.to_csv(path, index=False)
    assert main(["collinearity", "--data", str(path), "--output", str(out)]) == 0
    assert "Correlation clusters" in out.read_text()
    assert main(["collinearity", "--data", str(path), "--fail-on-finding"]) == 1
