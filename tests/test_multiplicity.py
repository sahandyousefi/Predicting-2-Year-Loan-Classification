import numpy as np
import pytest

from credit_risk.cli import main
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.evaluation.multiplicity import (
    Candidate,
    ambiguity_by_band,
    build_candidate,
    candidate_grid,
    multiplicity,
    multiplicity_study,
    rashomon_set,
)


@pytest.fixture(scope="module")
def df():
    return make_synthetic(SyntheticSpec(n=3000, base_rate=0.15, seed=4))


def test_rashomon_set_keeps_models_within_tolerance():
    auc = np.array([0.70, 0.75, 0.748, 0.73])
    assert rashomon_set(auc, 0.0).tolist() == [False, True, False, False]
    assert rashomon_set(auc, 0.002).tolist() == [False, True, True, False]
    assert rashomon_set(auc, 0.05).all()
    with pytest.raises(ValueError):
        rashomon_set(auc, -0.01)


def test_measures_on_a_known_matrix():
    pds = np.array(
        [
            [0.10, 0.30, 0.05, 0.40],
            [0.25, 0.30, 0.05, 0.10],
            [0.10, 0.10, 0.05, 0.40],
            [0.90, 0.90, 0.90, 0.90],
        ]
    )
    members = np.array([True, True, True, False])
    out = multiplicity(pds, members, baseline=0, cutoff=0.2)
    assert out["set_size"] == 3
    assert out["ambiguity"] == pytest.approx(0.75)
    assert out["discrepancy"] == pytest.approx(0.5)
    assert out["baseline_decline_rate"] == pytest.approx(0.5)
    assert out["decline_rate_min"] == pytest.approx(0.25)
    assert out["pd_range_median"] == pytest.approx(0.175)
    with pytest.raises(ValueError):
        multiplicity(pds, members, baseline=3, cutoff=0.2)


def test_fixed_rate_measures_ignore_the_level_of_the_pds():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.4, 500)
    pds = np.vstack([p, np.clip(p * 1.8, 0, 1), p / 2])
    out = multiplicity(pds, np.ones(3, dtype=bool), baseline=0, cutoff=0.15)
    assert out["ambiguity"] > 0.2
    assert out["ambiguity_fixed_rate"] == 0.0
    assert out["discrepancy_fixed_rate"] == 0.0


def test_ambiguity_is_concentrated_near_the_cutoff():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.0, 0.6, 2000)
    noise = rng.normal(0, 0.02, (5, p.size))
    pds = np.clip(np.vstack([p, p + noise]), 0, 1)
    table = ambiguity_by_band(pds, np.ones(6, dtype=bool), 0, cutoff=0.15)
    assert table["n"].sum() == p.size
    near = table.loc[table["band"] == "[0.1, 0.2)", "ambiguity"].item()
    far = table.loc[table["band"] == "[0.3, 0.5)", "ambiguity"].item()
    assert near > 0.3 and far == 0.0


def test_candidate_grid_and_builders():
    grid = candidate_grid(n_resamples=3)
    assert len(grid) == 15
    assert {c.resample for c in grid} == {0, 1, 2}
    assert "logistic(C=0.1)#2" in {c.label for c in grid}
    with pytest.raises(ValueError):
        candidate_grid(n_resamples=0)
    with pytest.raises(ValueError):
        build_candidate(Candidate("random_forest"))


def test_study_grows_with_the_tolerance(df):
    configs = (("logistic", {"C": 0.1}), ("logistic", {"C": 1.0}))
    result = multiplicity_study(
        df, epsilons=(0.0, 0.005, 0.05), configs=configs, n_resamples=3, seed=2
    )
    table = result.by_epsilon
    assert len(result.candidates) == 6
    assert result.candidates["auc_gap"].iloc[0] == 0.0
    assert table["set_size"].tolist()[0] == 1
    assert table["ambiguity"].iloc[0] == 0.0
    assert table["set_size"].is_monotonic_increasing
    assert table["ambiguity"].is_monotonic_increasing
    assert (table["discrepancy"] <= table["ambiguity"] + 1e-12).all()
    assert table["ambiguity"].iloc[-1] > 0
    assert result.by_band["n"].sum() == 600
    assert result.cutoff == pytest.approx(0.08 / 0.53)


def test_cli_writes_tables(tmp_path, capsys):
    code = main(
        [
            "multiplicity",
            "--n",
            "2000",
            "--resamples",
            "2",
            "--epsilons",
            "0",
            "0.01",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert "ambiguity" in capsys.readouterr().out
    for name in ("multiplicity.csv", "multiplicity_by_band.csv", "multiplicity.md"):
        assert (tmp_path / name).exists()
