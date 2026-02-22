import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.missing_data import (
    ImputeThenEngineer,
    build_strategy,
    inject_missing,
    missing_data_study,
    missing_probability,
)
from credit_risk.features.engineering import FEATURE_COLUMNS


@pytest.fixture(scope="module")
def df():
    return make_synthetic(SyntheticSpec(n=3000, base_rate=0.2, seed=4))


def test_probabilities_hit_the_rate():
    z = np.random.default_rng(0).normal(size=5000)
    p = missing_probability(z, 0.25, 2.0)
    assert p.mean() == pytest.approx(0.25)
    assert np.corrcoef(z, p)[0, 1] > 0.8
    with pytest.raises(ValueError):
        missing_probability(z, 1.0, 1.0)


@pytest.mark.parametrize("mechanism", ["mcar", "mar", "mnar"])
def test_injected_rate_and_untouched_columns(df, mechanism):
    out = inject_missing(df, ["rev_util", "monthly_inc"], 0.3, mechanism, seed=1)
    for col in ("rev_util", "monthly_inc"):
        assert out[col].isna().mean() == pytest.approx(0.3, abs=0.03)
    assert not out.drop(columns=["rev_util", "monthly_inc"]).isna().any().any()
    assert not df.isna().any().any()


def test_mechanisms_differ_in_what_drives_missingness(df):
    def gap(mechanism, by):
        miss = inject_missing(df, ["monthly_inc"], 0.3, mechanism, seed=2)[
            "monthly_inc"
        ].isna()
        return df.loc[miss, by].mean() - df.loc[~miss, by].mean()

    assert abs(gap("mcar", "age")) < 1.5
    assert gap("mar", "age") > 5
    assert gap("mnar", "monthly_inc") > 1000
    with pytest.raises(ValueError):
        inject_missing(df, ["age"], 0.3, "mar")
    with pytest.raises(ValueError):
        inject_missing(df, ["age"], 0.3, "mixed")


def test_impute_then_engineer_derives_features_from_imputed_inputs(df):
    masked = inject_missing(df, ["monthly_inc"], 0.3, "mcar", seed=3)
    prep = ImputeThenEngineer("median", indicator=True).fit(masked)
    out = prep.transform(masked)
    assert list(out.columns) == [*FEATURE_COLUMNS, "monthly_inc_missing"]
    assert not out.isna().any().any()
    median = masked["monthly_inc"].median()
    rows = masked["monthly_inc"].isna()
    assert np.allclose(out.loc[rows, "log_monthly_inc"], np.log1p(median))
    assert out["monthly_inc_missing"].sum() == rows.sum()


def test_every_strategy_scores_masked_data(df):
    masked = inject_missing(df, ["rev_util", "late_30_59"], 0.3, "mnar", seed=5)
    y = df["dlq_2yrs"].to_numpy()
    for name in ("median", "median_indicator", "iterative", "gbm_native"):
        p = build_strategy(name).fit(masked, y).predict_proba(masked)[:, 1]
        assert np.isfinite(p).all() and 0 < p.mean() < 1
    with pytest.raises(ValueError):
        build_strategy("drop")


def test_indicator_recovers_self_masked_signal():
    df = make_synthetic(SyntheticSpec(n=6000, base_rate=0.2, seed=8))
    table = missing_data_study(
        df,
        columns=["rev_util"],
        rate=0.4,
        strength=3.0,
        mechanisms=["mnar"],
        strategies=["median", "median_indicator"],
        repeats=2,
    )
    loss = table.set_index("strategy")["auc_loss"]
    assert loss["median_indicator"] < loss["median"]
    assert isinstance(table, pd.DataFrame) and len(table) == 2


def test_cli(tmp_path, capsys):
    args = ["missing-data", "--n", "1500", "--repeats", "2"]
    assert main([*args, "--output-dir", str(tmp_path)]) == 0
    assert (tmp_path / "missing_data.csv").exists()
    assert "gbm_native" in capsys.readouterr().out
