import numpy as np
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.validation.reproducibility import (
    check_reproducibility,
    coefficient_vector,
    train_once,
)


@pytest.fixture(scope="module")
def df():
    return make_synthetic(SyntheticSpec(n=600, seed=11))


def test_logistic_is_reproducible(df):
    result = check_reproducibility(df, model="logistic", seed=3, n_runs=3)
    assert result.passed
    assert result.data_hashes_identical
    assert result.max_abs_prob_diff <= 1e-8
    assert result.max_abs_coef_diff is not None
    assert result.max_abs_coef_diff <= 1e-8


def test_seed_change_moves_predictions(df):
    result = check_reproducibility(df, model="logistic", seed=3)
    assert result.seed_sensitivity is not None
    assert result.seed_sensitivity > 1e-6


def test_tree_model_has_no_coefficients(df):
    result = check_reproducibility(df, model="hist_gbm", seed=0, compare_seed=False)
    assert result.max_abs_coef_diff is None
    assert result.seed_sensitivity is None
    assert result.passed


def test_scorecard_coefficients_found(df):
    out = train_once(df, model="scorecard", seed=0)
    assert out.coefficients is not None
    assert np.all(np.isfinite(out.coefficients))


def test_nondeterministic_loader_fails(df):
    calls = {"n": 0}

    def loader():
        calls["n"] += 1
        shuffled = df.sample(frac=1.0, random_state=calls["n"])
        return shuffled.reset_index(drop=True)

    result = check_reproducibility(loader, seed=0, compare_seed=False)
    assert not result.data_hashes_identical
    assert not result.passed
    assert "fail" in result.to_markdown()


def test_coefficient_vector_none_for_plain_object():
    assert coefficient_vector(object()) is None


def test_requires_two_runs(df):
    with pytest.raises(ValueError):
        check_reproducibility(df, n_runs=1)


def test_cli_reproduce(df, tmp_path):
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    report = tmp_path / "repro.md"
    code = main(["reproduce", "--data", str(path), "--output", str(report)])
    assert code == 0
    assert "Overall: pass" in report.read_text()
