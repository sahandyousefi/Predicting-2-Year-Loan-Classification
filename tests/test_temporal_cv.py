import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.evaluation.temporal_cv import (
    VINTAGE_INDEX,
    drifting_vintages,
    fit_predict,
    random_cv_auc,
    recency_weights,
    selection_table,
    temporal_cv_study,
    time_cv_auc,
)
from credit_risk.features.engineering import FEATURE_COLUMNS, TARGET, build_xy


@pytest.fixture(scope="module")
def data():
    df = drifting_vintages(n_per_vintage=400, n_vintages=8, seed=3)
    X, y = build_xy(df)
    return X[FEATURE_COLUMNS], y.to_numpy(), df[VINTAGE_INDEX].to_numpy()


def test_drifting_vintages_layout():
    df = drifting_vintages(n_per_vintage=500, n_vintages=6, seed=1)
    assert len(df) == 3000
    assert df[VINTAGE_INDEX].value_counts().eq(500).all()
    assert df[TARGET].mean() == pytest.approx(0.15, abs=0.02)
    with pytest.raises(ValueError):
        drifting_vintages(n_vintages=2)


def test_utilization_effect_weakens_over_time():
    df = drifting_vintages(n_per_vintage=6000, n_vintages=4, seed=2)
    high = df["rev_util"] > df["rev_util"].median()
    gap = df.groupby([VINTAGE_INDEX, high])[TARGET].mean().unstack()
    diff = (gap[True] - gap[False]).to_numpy()
    assert diff[0] > diff[-1] + 0.05


def test_recency_weights():
    t = np.array([0, 2, 4, 4])
    assert np.allclose(recency_weights(t, None), 1.0)
    assert np.allclose(recency_weights(t, 2.0), [0.25, 0.5, 1.0, 1.0])
    with pytest.raises(ValueError):
        recency_weights(t, 0.0)


def test_fit_predict_and_schemes(data):
    X, y, t = data
    p = fit_predict("logistic", 4.0, X[t < 6], y[t < 6], t[t < 6], X[t >= 6])
    assert p.shape == ((t >= 6).sum(),)
    assert ((p > 0) & (p < 1)).all()
    assert 0.6 < random_cv_auc(X, y, t, "logistic", None, n_splits=3) < 0.9
    assert 0.6 < time_cv_auc(X, y, t, "logistic", None, min_train=5) < 0.9
    with pytest.raises(ValueError):
        time_cv_auc(X, y, t, "logistic", None, min_train=8)
    with pytest.raises(ValueError):
        fit_predict("svm", None, X, y, t, X)


def test_selection_table_on_known_runs():
    runs = pd.DataFrame(
        {
            "repeat": [0, 0, 1, 1],
            "candidate": ["a", "b", "a", "b"],
            "random_cv": [0.80, 0.78, 0.81, 0.79],
            "time_cv": [0.75, 0.77, 0.74, 0.76],
            "future": [0.70, 0.73, 0.71, 0.72],
        }
    )
    table = selection_table(runs).set_index("scheme")
    assert table.loc["random_cv", "selected"] == "a"
    assert table.loc["random_cv", "regret"] == pytest.approx(0.02)
    assert table.loc["time_cv", "selected"] == "b"
    assert table.loc["time_cv", "regret"] == pytest.approx(0.0)
    assert table.loc["time_cv", "rank_correlation"] == pytest.approx(1.0)


def test_time_ordered_folds_track_the_future():
    result = temporal_cv_study(
        candidates=(("logistic", None), ("logistic", 2.0)),
        n_per_vintage=800,
        n_vintages=8,
        n_future=1,
        min_train=4,
        repeats=1,
        seed=4,
    )
    table = result.candidates.set_index("candidate")
    assert (table["optimism_random"] > table["optimism_time"]).all()
    assert (
        table.loc["logistic, h=2", "future"] > table.loc["logistic, h=none", "future"]
    )
    selection = result.selection.set_index("scheme")
    assert selection.loc["time_cv", "selected"] == "logistic, h=2"
    with pytest.raises(ValueError):
        temporal_cv_study(n_vintages=6, n_future=2, min_train=4)


def test_cli_writes_tables(tmp_path, capsys):
    code = main(
        [
            "temporal-cv",
            "--n-per-vintage",
            "300",
            "--n-vintages",
            "7",
            "--n-future",
            "1",
            "--repeats",
            "1",
            "--half-lives",
            "none",
            "2",
            "--models",
            "logistic",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert "regret" in capsys.readouterr().out
    for name in ("temporal_cv.csv", "temporal_cv_selection.csv", "temporal_cv.md"):
        assert (tmp_path / name).exists()
