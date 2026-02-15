import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from credit_risk.cli import main
from credit_risk.features.engineering import build_xy
from credit_risk.models.gam import GAM_FEATURES, SplineGAM
from credit_risk.models.registry import build_model


@pytest.fixture(scope="module")
def split(credit_df):
    X, y = build_xy(credit_df)
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)


@pytest.fixture(scope="module")
def fitted(split):
    X_tr, _, y_tr, _ = split
    return build_model("gam").fit(X_tr, y_tr)


def test_registry_gam_ranks_and_converges(fitted, split):
    _, X_te, _, y_te = split
    assert fitted.converged_
    assert fitted.terms_ == GAM_FEATURES
    assert roc_auc_score(y_te, fitted.predict_proba(X_te)[:, 1]) > 0.65


def test_contributions_add_up_to_the_logit(fitted, split):
    _, X_te, _, _ = split
    total = fitted.contributions(X_te).sum(axis=1) + fitted.coef_[0]
    np.testing.assert_allclose(total, fitted.decision_function(X_te))


def test_terms_are_centred_on_the_training_sample(fitted, split):
    X_tr, _, _, _ = split
    means = fitted.contributions(X_tr).mean()
    np.testing.assert_allclose(means, 0.0, atol=1e-10)


def test_recovers_a_nonlinear_shape():
    rng = np.random.default_rng(0)
    n = 6000
    X = pd.DataFrame({"u": rng.uniform(-2, 2, n), "noise": rng.normal(size=n)})
    y = (rng.random(n) < 1 / (1 + np.exp(-(X["u"] ** 2 - 1.5)))).astype(int)
    gam = SplineGAM(lam=1.0).fit(X, y)
    shapes = gam.shape_functions(n_points=41)
    u = shapes[shapes["feature"] == "u"]
    truth = u["x"] ** 2 - np.mean(X["u"].clip(*gam.bounds_["u"]) ** 2)
    assert np.corrcoef(u["f"], truth)[0, 1] > 0.98
    terms = gam.term_table().set_index("feature")
    assert terms.loc["u", "range"] > 5 * terms.loc["noise", "range"]
    assert terms.loc["u", "direction"] == 0


def test_large_penalty_shrinks_curves_to_lines_and_lowers_edf(split):
    X_tr, _, y_tr, _ = split
    loose = SplineGAM(lam=0.1, features=["age", "rev_util"]).fit(X_tr, y_tr)
    stiff = SplineGAM(lam=1e6, features=["age", "rev_util"]).fit(X_tr, y_tr)
    assert stiff.edf_["age"] < loose.edf_["age"]
    assert stiff.edf_["age"] == pytest.approx(1.0, abs=0.05)
    curve = stiff.shape_functions().query("feature == 'age'")
    second = np.diff(curve["f"].to_numpy(), n=2)
    assert np.abs(second).max() < 1e-3


def test_bands_cover_the_estimate_and_constant_columns_are_dropped(split):
    X_tr, _, y_tr, _ = split
    X = X_tr.assign(flat=1.0)
    gam = SplineGAM(features=["age", "flat"]).fit(X, y_tr)
    assert gam.terms_ == ["age"]
    shapes = gam.shape_functions()
    assert (shapes["lower"] <= shapes["f"]).all()
    assert (shapes["upper"] >= shapes["f"]).all()
    assert (shapes["se"] > 0).all()


def test_cli_writes_shapes_and_comparison(credit_df, tmp_path):
    path = tmp_path / "data.csv"
    credit_df.to_csv(path, index=False)
    code = main(
        ["gam", "--data", str(path), "--output-dir", str(tmp_path), "--knots", "6"]
    )
    assert code == 0
    shapes = pd.read_csv(tmp_path / "gam_shapes.csv")
    assert set(shapes["feature"]) == set(GAM_FEATURES)
    table = pd.read_csv(tmp_path / "gam_comparison.csv")
    assert set(table["model"]) == {"scorecard", "gam", "hist_gbm"}
