import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.data.vintage import add_vintage
from credit_risk.evaluation.rating_stability import (
    migration_matrix,
    migration_summary,
    rank_order_tau,
    rating_stability,
    refit_schedule,
)
from credit_risk.portfolio.master_scale import geometric_scale


@pytest.fixture(scope="module")
def vintages():
    df = make_synthetic(SyntheticSpec(n=8000, base_rate=0.1, seed=5))
    return add_vintage(df, n_months=12, seed=5)


@pytest.fixture(scope="module")
def scale():
    return geometric_scale(n_grades=6, pd_min=0.01, pd_max=0.5)


def test_schedule_windows_end_before_panel():
    months = pd.period_range("2020-01", periods=24, freq="M")
    windows, panel = refit_schedule(months, window=12, step=2, panel_months=4)
    assert panel == pd.Period("2021-09", "M")
    assert windows[-1] == (pd.Period("2020-09", "M"), panel)
    assert windows[0][0] == pd.Period("2020-01", "M")
    assert all((b - a).n == 12 for a, b in windows)
    assert [w[1] for w in windows] == sorted(w[1] for w in windows)
    with pytest.raises(ValueError):
        refit_schedule(months, window=20, step=2, panel_months=4)
    with pytest.raises(ValueError, match="two refits"):
        refit_schedule(months, window=20, step=2, panel_months=3)


def test_rank_order_tau():
    report = pd.DataFrame(
        {"n": [50, 50, 5, 50], "default_rate": [0.01, 0.05, 0.9, 0.2]}
    )
    assert rank_order_tau(report, min_n=30) == pytest.approx(1.0)
    report.loc[3, "default_rate"] = 0.03
    assert rank_order_tau(report, min_n=30) < 1.0
    assert np.isnan(rank_order_tau(report, min_n=100))


def test_migration_summary_known_matrix():
    grade_from = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    grade_to = np.array([0, 1, 1, 0, 2, 2, 2, 0])
    counts = migration_matrix(grade_from, grade_to, 3)
    assert counts.to_numpy().sum() == 8
    stats = migration_summary(counts)
    assert stats["stay"] == pytest.approx(5 / 8)
    assert stats["upgrade"] == pytest.approx(2 / 8)
    assert stats["downgrade"] == pytest.approx(1 / 8)
    assert stats["within_one"] == pytest.approx(7 / 8)
    assert stats["mean_abs_notch"] == pytest.approx(4 / 8)
    trace = 0.5 + 0.5 + 0.75
    assert stats["shorrocks"] == pytest.approx((3 - trace) / 2)


def test_identity_migration_has_zero_mobility():
    g = np.array([0, 1, 2, 3, 3])
    stats = migration_summary(migration_matrix(g, g, 5))
    assert stats["stay"] == 1.0 and stats["shorrocks"] == 0.0


def test_rating_stability_end_to_end(vintages, scale):
    result = rating_stability(vintages, scale, window=6, step=2, panel_months=3)
    assert len(result.refits) == 2
    assert len(result.migrations) == len(result.matrices) == 1
    panel_n = result.grade_reports[0]["n"].sum()
    assert result.matrices[0].to_numpy().sum() == panel_n
    assert (result.refits["panel_auc"] > 0.7).all()
    assert (result.refits["kendall_tau"] > 0.6).all()
    assert result.migrations.loc[0, "stay"] > 0.8


def test_gbm_refits_migrate_more_than_logistic(vintages, scale):
    lin = rating_stability(vintages, scale, window=6, step=2, panel_months=3)
    gbm = rating_stability(
        vintages, scale, window=6, step=2, panel_months=3, model="hist_gbm"
    )
    assert gbm.migrations["stay"].mean() < lin.migrations["stay"].mean()


def test_requires_vintage(scale):
    with pytest.raises(ValueError, match="vintage"):
        rating_stability(make_synthetic(SyntheticSpec(n=100)), scale)


def test_cli_rating_stability(tmp_path):
    code = main(
        [
            "rating-stability",
            "--n",
            "4000",
            "--months",
            "10",
            "--window",
            "4",
            "--panel-months",
            "2",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert (tmp_path / "migrations.csv").exists()
    assert (tmp_path / "migration_1.csv").exists()
