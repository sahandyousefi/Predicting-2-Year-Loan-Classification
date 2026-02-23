import numpy as np
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.label_noise import (
    correct_pd,
    detection_study,
    flip_labels,
    flip_rates,
    label_noise_study,
    suspect_labels,
)


@pytest.fixture(scope="module")
def df():
    return make_synthetic(SyntheticSpec(n=4000, base_rate=0.15, seed=6))


def test_flip_rates_by_mechanism(df):
    y = df["dlq_2yrs"].to_numpy()
    noisy, flipped = flip_labels(df, y, 0.1, "symmetric", seed=1)
    assert flipped.mean() == pytest.approx(0.1, abs=0.015)
    assert np.array_equal(noisy[flipped], 1 - y[flipped])
    assert np.array_equal(noisy[~flipped], y[~flipped])
    _, missed = flip_labels(df, y, 0.2, "missed_default", seed=1)
    assert not missed[y == 0].any()
    assert missed[y == 1].mean() == pytest.approx(0.2, abs=0.04)
    noisy0, none = flip_labels(df, y, 0.0, "feature")
    assert not none.any() and np.array_equal(noisy0, y)


def test_feature_noise_follows_the_driver(df):
    y = df["dlq_2yrs"].to_numpy()
    _, flipped = flip_labels(df, y, 0.1, "feature", "age", -2.0, seed=2)
    assert flipped.mean() == pytest.approx(0.1, abs=0.015)
    assert df.loc[flipped, "age"].mean() < df.loc[~flipped, "age"].mean() - 8


def test_invalid_arguments(df):
    y = df["dlq_2yrs"].to_numpy()
    with pytest.raises(ValueError):
        flip_labels(df, y, 0.1, "adversarial")
    with pytest.raises(ValueError):
        flip_labels(df, y, 0.5)
    with pytest.raises(ValueError):
        correct_pd(np.array([0.3]), 0.5, 0.5)


def test_correction_inverts_class_conditional_noise():
    p = np.linspace(0.01, 0.99, 50)
    rho0, rho1 = flip_rates("symmetric", 0.1)
    noisy = rho0 + (1 - rho0 - rho1) * p
    assert np.allclose(correct_pd(noisy, rho0, rho1), p)
    assert flip_rates("missed_default", 0.2) == (0.0, 0.2)
    assert flip_rates("feature", 0.2) is None


def test_symmetric_noise_keeps_ranking_and_breaks_calibration(df):
    table = label_noise_study(
        df, rates=(0.0, 0.15), mechanisms=("symmetric",), repeats=2
    ).set_index("rate")
    clean, noisy = table.loc[0.0], table.loc[0.15]
    assert clean["coef_shift"] == 0 and clean["norm_ratio"] == 1
    assert abs(noisy["roc_auc"] - clean["roc_auc"]) < 0.01
    assert noisy["ece"] > 3 * clean["ece"] and noisy["mean_pd_gap"] > 0.05
    assert noisy["ece_corrected"] < noisy["ece"] / 2
    assert noisy["norm_ratio"] < 0.9


def test_feature_noise_lowers_auc(df):
    table = label_noise_study(
        df, rates=(0.0, 0.2), mechanisms=("feature",), repeats=2
    ).set_index("rate")
    assert table.loc[0.2, "roc_auc"] < table.loc[0.0, "roc_auc"] - 0.02
    assert np.isnan(table.loc[0.2, "ece_corrected"])


def test_suspects_rank_flipped_rows_first(df):
    y = df["dlq_2yrs"].to_numpy()
    noisy, flipped = flip_labels(df, y, 0.1, "symmetric", seed=3)
    s = suspect_labels(df, noisy, folds=4)
    assert list(s.columns) == ["label", "pd_oof", "self_confidence", "suspect"]
    assert s.loc[flipped, "self_confidence"].mean() < 0.5
    assert s.loc[flipped, "suspect"].mean() > 2 * s.loc[~flipped, "suspect"].mean()


def test_detection_beats_random_choice(df):
    table = detection_study(df, rates=(0.05,), mechanisms=("symmetric",), folds=4)
    row = table.iloc[0]
    assert row["precision"] > 2 * row["flip_share"]
    assert row["precision_at_k"] > row["precision"]
    assert row["ranking_auc"] > 0.85


def test_cli(tmp_path, capsys):
    args = ["label-noise", "--n", "1500", "--repeats", "1", "--rates", "0", "0.1"]
    assert main([*args, "--output-dir", str(tmp_path)]) == 0
    assert (tmp_path / "label_noise.csv").exists()
    assert (tmp_path / "label_noise_detection.csv").exists()
    assert "missed_default" in capsys.readouterr().out
