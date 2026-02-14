import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.schema import TARGET
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.validation.adversarial import (
    adversarial_validation,
    effective_sample_size,
    importance_weights,
)


def _sample(n: int, seed: int) -> pd.DataFrame:
    return make_synthetic(SyntheticSpec(n=n, seed=seed)).drop(columns=[TARGET])


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return _sample(2500, 1)


@pytest.fixture(scope="module")
def shifted() -> pd.DataFrame:
    current = _sample(1500, 2)
    current["rev_util"] = current["rev_util"] * 1.4
    return current


def test_exchangeable_samples_show_no_shift(reference):
    result = adversarial_validation(reference, _sample(1500, 2))
    assert not result.shift
    assert result.auc_low < 0.5 < result.auc_high
    assert result.effective_sample_size > 0.9 * len(reference)


def test_shift_is_detected_and_attributed(reference, shifted):
    result = adversarial_validation(reference, shifted)
    assert result.shift
    assert result.auc > 0.55
    assert result.drivers["feature"].iloc[0] == "rev_util"
    assert result.drivers.set_index("feature").loc["rev_util", "univariate_auc"] > 0.55
    assert "shift detected" in result.to_markdown()


def test_weights_move_the_reference_towards_the_current_sample(reference, shifted):
    result = adversarial_validation(reference, shifted)
    assert len(result.weights) == len(reference)
    assert result.weights.mean() == pytest.approx(1.0)
    weighted = np.average(reference["rev_util"], weights=result.weights)
    plain = reference["rev_util"].mean()
    target = shifted["rev_util"].mean()
    assert abs(weighted - target) < 0.5 * abs(plain - target)
    assert result.effective_sample_size < len(reference)


def test_importance_weights_follow_bayes_rule():
    w = importance_weights(np.array([0.5, 0.5]), n_reference=200, n_current=100)
    assert np.allclose(w, 1.0)
    w = importance_weights(np.array([0.2, 0.5, 0.8]), 100, 100)
    assert w[2] / w[0] == pytest.approx(16.0)
    w = importance_weights(np.array([1.0, 0.5]), 100, 100, clip=0.9)
    assert w[0] / w[1] == pytest.approx(9.0)


def test_effective_sample_size_bounds():
    assert effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert effective_sample_size(np.r_[1.0, np.zeros(9)]) == pytest.approx(1)


def test_cli_writes_report_and_weights(reference, shifted, tmp_path):
    ref, cur = tmp_path / "ref.csv", tmp_path / "cur.csv"
    reference.to_csv(ref, index=False)
    shifted.to_csv(cur, index=False)
    report, weights = tmp_path / "adv.md", tmp_path / "w.csv"
    args = ["adversarial", str(ref), str(cur), "--folds", "3"]
    out = ["--output", str(report), "--weights-output", str(weights)]
    assert main(args + out) == 0
    assert report.read_text().startswith("# Adversarial validation")
    assert len(pd.read_csv(weights)) == len(reference)
    assert main(args + ["--fail-on-shift"]) == 1
