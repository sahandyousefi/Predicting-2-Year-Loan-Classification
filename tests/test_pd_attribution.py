import numpy as np
import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.models.persistence import save_bundle
from credit_risk.monitoring.pd_attribution import (
    DEFAULT_GROUPS,
    bundle_predict,
    shapley_pd_change,
)
from credit_risk.serving.app_logic import demo_bundle


@pytest.fixture(scope="module")
def bundle():
    return demo_bundle(n=1500, seed=0)


@pytest.fixture(scope="module")
def samples():
    ref = make_synthetic(SyntheticSpec(n=120, seed=1)).drop(columns="dlq_2yrs")
    cur = make_synthetic(SyntheticSpec(n=90, seed=2)).drop(columns="dlq_2yrs")
    cur["late_90"] += 1
    cur["rev_util"] *= 1.3
    return ref, cur


def test_contributions_add_up_to_the_change(bundle, samples):
    ref, cur = samples
    predict = bundle_predict(bundle)
    table = shapley_pd_change(predict, ref, cur)
    groups = table[table["group"] != "total"]
    delta = predict(cur).mean() - predict(ref).mean()
    assert groups["contribution"].sum() == pytest.approx(delta, abs=1e-12)
    assert table.iloc[-1]["contribution"] == pytest.approx(delta, abs=1e-12)
    assert set(groups["group"]) == set(DEFAULT_GROUPS)
    assert groups.iloc[0]["group"] in {"delinquency", "utilization"}


def test_additive_function_gives_mean_differences():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(size=(50, 3)), columns=["a", "b", "c"])
    cur = pd.DataFrame(rng.normal(1, 1, size=(40, 3)), columns=["a", "b", "c"])
    beta = {"a": 2.0, "b": -1.0, "c": 0.5}

    def predict(X):
        return sum(w * X[c] for c, w in beta.items()).to_numpy()

    groups = {"ab": ["a", "b"], "c": ["c"]}
    table = shapley_pd_change(predict, ref, cur, groups).set_index("group")
    diff = cur.mean() - ref.mean()
    expected_ab = beta["a"] * diff["a"] + beta["b"] * diff["b"]
    assert table.loc["ab", "contribution"] == pytest.approx(expected_ab)
    assert table.loc["c", "contribution"] == pytest.approx(beta["c"] * diff["c"])


def test_only_the_shifted_group_moves_the_pd(bundle):
    ref = make_synthetic(SyntheticSpec(n=150, seed=3)).drop(columns="dlq_2yrs")
    cur = ref.copy()
    cur[["late_30_59", "late_60_89", "late_90"]] += 1
    table = shapley_pd_change(bundle_predict(bundle), ref, cur).set_index("group")
    assert table.loc["delinquency", "share"] > 0.9


def test_sampled_pairs_approximate_the_full_change(bundle):
    ref = make_synthetic(SyntheticSpec(n=1000, seed=4)).drop(columns="dlq_2yrs")
    cur = make_synthetic(SyntheticSpec(n=1000, seed=5)).drop(columns="dlq_2yrs")
    cur["rev_util"] *= 1.5
    table = shapley_pd_change(bundle_predict(bundle), ref, cur, n_pairs=20_000)
    attrs = table.attrs
    sampled = attrs["mean_pd_current"] - attrs["mean_pd_reference"]
    full = attrs["mean_pd_current_full"] - attrs["mean_pd_reference_full"]
    assert table.iloc[-1]["contribution"] == pytest.approx(sampled)
    assert sampled == pytest.approx(full, abs=0.01)


def test_invalid_groups(samples):
    ref, cur = samples
    with pytest.raises(ValueError, match="more than one group"):
        shapley_pd_change(len, ref, cur, {"a": ["age"], "b": ["age"]})
    with pytest.raises(ValueError, match="not in the samples"):
        shapley_pd_change(len, ref, cur, {"a": ["salary"]})


def test_cli(bundle, samples, tmp_path, capsys):
    ref, cur = samples
    model = save_bundle(bundle, tmp_path / "model.joblib")
    paths = []
    for name, df in (("ref", ref), ("cur", cur)):
        paths.append(str(tmp_path / f"{name}.csv"))
        df.to_csv(paths[-1], index=False)
    out = tmp_path / "attribution.md"
    args = ["pd-attribution", *paths, "--model", str(model), "--output", str(out)]
    assert main(args) == 0
    assert "delinquency" in out.read_text()
    assert "on the full samples" in capsys.readouterr().out
