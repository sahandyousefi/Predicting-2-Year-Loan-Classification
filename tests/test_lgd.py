import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.recoveries import LGD_FEATURES, RecoverySpec, simulate_recoveries
from credit_risk.models.lgd import (
    FractionalLogitLGD,
    TwoStageLGD,
    compare_lgd_models,
    downturn_lgd,
    downturn_years,
    frye_jacobs_lgd,
    lgd_metrics,
)


@pytest.fixture(scope="module")
def sample():
    return simulate_recoveries(RecoverySpec(n_years=16, obligors_per_year=3000, seed=3))


def test_simulated_workouts(sample):
    f = sample.frame
    assert f["lgd"].between(0, 1).all()
    assert (f.loc[f["cured"] == 1, "lgd"] == 0).all()
    assert 0.25 < f["cured"].mean() < 0.55
    # Downturns raise expected LGD for the same accounts.
    assert sample.true_lgd(-2).mean() > sample.true_lgd(0).mean()
    assert sample.true_lgd(0).mean() > sample.true_lgd(2).mean()


def test_fractional_logit_recovers_constant_mean():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2))
    y = rng.beta(2, 3, 2000)
    pred = FractionalLogitLGD().fit(X, y).predict(X)
    assert pred.mean() == pytest.approx(y.mean(), abs=1e-3)
    assert pred.std() < 0.02


def test_two_stage_components_track_truth(sample):
    f = sample.frame
    model = TwoStageLGD().fit(f[LGD_FEATURES], f["lgd"], f["cured"])
    cure, loss = model.predict_components(f[LGD_FEATURES])
    true_cure, true_loss = sample.components(f["factor"])
    assert np.corrcoef(cure, true_cure)[0, 1] > 0.8
    assert np.corrcoef(loss, true_loss)[0, 1] > 0.8
    assert model.predict(f[LGD_FEATURES]).mean() == pytest.approx(
        f["lgd"].mean(), abs=0.01
    )
    with pytest.raises(ValueError):
        TwoStageLGD().fit(f[LGD_FEATURES], f["lgd"], np.zeros(len(f)))


def test_models_beat_the_mean_on_holdout(sample):
    f = sample.frame
    tr, te = f.iloc[::2], f.iloc[1::2]
    table = compare_lgd_models(
        tr[LGD_FEATURES],
        tr["lgd"],
        tr["cured"],
        te[LGD_FEATURES],
        te["lgd"],
        te["cured"],
    ).set_index("model")
    assert table.loc["Two-stage", "r2"] > table.loc["Long-run mean", "r2"] + 0.1
    assert table.loc["Two-stage", "cure_auc"] > 0.6


def test_lgd_metrics_perfect_and_biased():
    y = np.array([0.0, 0.5, 1.0])
    assert lgd_metrics(y, y) == {"mae": 0.0, "rmse": 0.0, "r2": 1.0, "bias": 0.0}
    assert lgd_metrics(y, y + 0.1)["bias"] == pytest.approx(0.1)


def test_frye_jacobs_properties():
    dr = np.array([0.01, 0.03, 0.1, 0.3])
    lgd = frye_jacobs_lgd(0.03, 0.4, 0.1, dr)
    assert (np.diff(lgd) > 0).all()
    assert lgd[1] == pytest.approx(0.4, abs=0.05)
    assert ((lgd > 0) & (lgd < 1)).all()


def test_downturn_years():
    rate = pd.Series([0.02, 0.05, 0.03, 0.08], index=[2001, 2002, 2003, 2004])
    assert downturn_years(rate, 0.5) == [2004, 2002]
    assert downturn_years(rate, 0.01) == [2004]


def test_downturn_estimates_exceed_long_run(sample):
    table, context = downturn_lgd(sample.frame, LGD_FEATURES, exposures_per_year=3000)
    est = table.set_index("method")["lgd"]
    long_run = est["Long-run, default-weighted"]
    assert est["Observed in downturn years"] > long_run
    assert est["Two-stage model with macro at downturn rate"] > long_run
    assert est["Frye-Jacobs at 99.9% conditional rate"] > long_run
    assert context["cdr"] > context["downturn_default_rate"] > 0
    assert 0 < context["rho"] < 0.3
    no_rate, ctx = downturn_lgd(sample.frame, LGD_FEATURES)
    assert "rho" not in ctx and len(no_rate) == 5


def test_cli_lgd(tmp_path, capsys):
    out = tmp_path / "lgd.csv"
    code = main(["lgd", "--years", "12", "--obligors", "2000", "--output", str(out)])
    assert code == 0
    assert "Two-stage" in capsys.readouterr().out
    assert "Simulator truth at downturn factor" in set(pd.read_csv(out)["method"])
