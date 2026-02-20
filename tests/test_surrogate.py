import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from credit_risk.cli import main
from credit_risk.explain.surrogate import (
    fidelity,
    fidelity_by_depth,
    fit_surrogate,
    leaf_rules,
    model_log_odds,
)
from credit_risk.features.engineering import build_xy
from credit_risk.models.registry import build_model


@pytest.fixture(scope="module")
def fitted(credit_df):
    X, y = build_xy(credit_df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0
    )
    model = build_model("hist_gbm", max_iter=60).fit(X_tr, y_tr)
    return model, X_tr, X_te, y_te


def test_fidelity_of_identical_scores_is_perfect():
    rng = np.random.default_rng(0)
    t = rng.normal(size=200)
    y = (rng.uniform(size=200) < 1 / (1 + np.exp(-t))).astype(int)
    f = fidelity(t, t, y, cutoff=0.5)
    assert f["r2"] == pytest.approx(1.0)
    assert f["agreement"] == 1.0 and f["kappa"] == pytest.approx(1.0)
    assert f["auc_teacher"] == f["auc_surrogate"]


def test_fidelity_rises_with_depth(fitted):
    model, X_tr, X_te, y_te = fitted
    table = fidelity_by_depth(model, X_tr, X_te, y_te, depths=(1, 3, 6))
    assert list(table["depth"]) == [1, 3, 6]
    assert table["r2"].is_monotonic_increasing
    assert table["leaves"].is_monotonic_increasing
    assert (table["leaves"] <= 2 ** table["depth"]).all()
    assert (table["auc_surrogate"] <= table["auc_teacher"] + 0.02).all()
    assert 0 < table.attrs["cutoff"] < 1


def test_approval_rate_is_validated(fitted):
    model, X_tr, X_te, y_te = fitted
    with pytest.raises(ValueError):
        fidelity_by_depth(model, X_tr, X_te, y_te, approval_rate=1.0)


def test_leaf_rules_cover_training_sample(fitted):
    model, X_tr, _, _ = fitted
    tree = fit_surrogate(X_tr, model_log_odds(model, X_tr), max_depth=3)
    rules = leaf_rules(tree, list(X_tr.columns))
    assert len(rules) == tree.get_n_leaves()
    assert rules["n_train"].sum() == len(X_tr)
    assert rules["pd"].is_monotonic_decreasing
    leaf_ids = tree.apply(X_tr)
    means = pd.Series(model_log_odds(model, X_tr)).groupby(leaf_ids).mean()
    assert sorted(rules["log_odds"].round(8)) == sorted(means.round(8))


def test_leaf_rules_merge_repeated_splits():
    X = pd.DataFrame({"a": np.arange(100.0), "b": np.zeros(100)})
    target = np.where(X["a"] > 80, 3.0, np.where(X["a"] > 40, 1.0, 0.0))
    tree = fit_surrogate(X, target, max_depth=2, min_samples_leaf=5)
    rules = leaf_rules(tree, ["a", "b"])
    assert all(r.count("a") == 1 for r in rules["rule"])
    assert any(" < a <= " in r for r in rules["rule"])


def test_cli_surrogate(tmp_path, capsys):
    code = main(
        [
            "surrogate",
            "--n",
            "1500",
            "--depths",
            "1",
            "2",
            "--rules-depth",
            "2",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert (tmp_path / "fidelity.csv").exists() and (tmp_path / "rules.csv").exists()
    assert "Leaves of the depth-2 surrogate" in capsys.readouterr().out
