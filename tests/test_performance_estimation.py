import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.cli import main
from credit_risk.config import CostConfig
from credit_risk.data.schema import FEATURES, TARGET
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.monitoring.performance_estimation import (
    METRICS,
    SCENARIOS,
    decompose_change,
    density_weights,
    estimation_study,
    expected_auc,
    expected_performance,
    realized_performance,
    sample_performance,
    scenario_sample,
)
from credit_risk.serving.app_logic import demo_bundle

COST = CostConfig(lgd=0.45, ead=1.0, margin=0.08)


@pytest.fixture(scope="module")
def pds():
    return np.random.default_rng(0).beta(1.0, 6.0, size=4000)


def test_expected_auc_of_two_applicants():
    # One default: applicant 1 with weight 0.8 * 0.9, applicant 2 with 0.1 * 0.2.
    assert expected_auc([0.8, 0.1]) == pytest.approx(0.72 / 0.74)
    assert expected_auc([0.3, 0.3]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="no pair"):
        expected_auc([0.0, 0.0])


def test_expectations_match_simulated_outcomes(pds):
    approved = pds < 0.15
    table = expected_performance(pds, approved, COST, n_draws=50)
    rng = np.random.default_rng(1)
    draws = pd.DataFrame(
        [
            realized_performance(rng.uniform(size=len(pds)) < pds, pds, approved, COST)
            for _ in range(400)
        ]
    )
    errors = (draws.mean() - table["expected"]) / (draws.std() / np.sqrt(len(draws)))
    assert (errors.abs() < 4).all()


def test_range_contains_realized_values_of_calibrated_pds(pds):
    approved = pds < 0.15
    table = expected_performance(pds, approved, COST, n_draws=400)
    assert (
        (table["low"] < table["expected"]) & (table["expected"] < table["high"])
    ).all()
    rng = np.random.default_rng(2)
    inside = []
    for _ in range(200):
        y = rng.uniform(size=len(pds)) < pds
        real = pd.Series(realized_performance(y, pds, approved, COST))
        inside.append((real >= table["low"]) & (real <= table["high"]))
    coverage = pd.DataFrame(inside).mean()
    assert coverage.between(0.89, 0.99).all()


def test_realized_performance_by_hand():
    y, p = [1, 0, 0, 1], [0.1, 0.05, 0.4, 0.5]
    out = realized_performance(y, p, np.array(p) < 0.2, COST)
    assert out["auc"] == pytest.approx(roc_auc_score(y, p))
    assert out["default_rate"] == 0.5 and out["bad_rate_approved"] == 0.5
    assert out["profit"] == pytest.approx((0.08 - 0.45) / 4)


def test_no_approvals():
    table = expected_performance([0.3, 0.4, 0.6], np.zeros(3, bool), COST, n_draws=50)
    assert table.loc["profit", ["expected", "low", "high"]].tolist() == [0, 0, 0]
    assert np.isnan(table.loc["bad_rate_approved", "expected"])


def test_effects_add_up_to_the_change():
    expected = pd.DataFrame(
        {"expected": 0.7, "low": 0.68, "high": 0.72}, index=list(METRICS)
    )
    table = decompose_change(
        dict.fromkeys(METRICS, 0.8), expected, dict.fromkeys(METRICS, 0.65)
    )
    assert table["mix_effect"].to_numpy() == pytest.approx(-0.1)
    assert table["model_effect"].to_numpy() == pytest.approx(-0.05)
    assert table["outside_range"].all()


def test_density_weights_move_the_reference_mix():
    ref = make_synthetic(SyntheticSpec(n=3000, seed=1))[FEATURES]
    cur = scenario_sample("higher utilization", 2000, 0.15, seed=2)[FEATURES]
    w = density_weights(ref, cur)
    moved = np.average(ref["rev_util"], weights=w)
    assert ref["rev_util"].mean() + 0.05 < moved
    assert moved == pytest.approx(cur["rev_util"].mean(), abs=0.04)


def test_scenarios_change_what_they_name():
    samples = {s: scenario_sample(s, 3000, 0.15, seed=4) for s in SCENARIOS}
    base = samples["no change"]
    late = samples["no past due payments"][["late_30_59", "late_60_89", "late_90"]]
    assert (late == 0).all(axis=None)
    odds = samples["higher default odds"]
    pd.testing.assert_frame_equal(odds[FEATURES], base[FEATURES])
    assert odds[TARGET].mean() > base[TARGET].mean() + 0.03
    weak = samples["weaker relation"]
    pd.testing.assert_frame_equal(weak[FEATURES], base[FEATURES])
    assert weak[TARGET].mean() == pytest.approx(base[TARGET].mean(), abs=0.02)
    with pytest.raises(ValueError, match="scenario"):
        scenario_sample("other", 10, 0.15, seed=0)


def test_study_separates_a_new_mix_from_a_weaker_model():
    table = estimation_study(
        COST,
        scenarios=("no past due payments", "weaker relation"),
        n=3000,
        n_reference=5000,
        repeats=3,
        n_draws=100,
    )
    auc = table[table["metric"] == "auc"].set_index("scenario")
    # Both samples lose AUC against the reference, for different reasons.
    assert (auc["realized"] < auc["carried_forward"] - 0.04).all()
    mix, weak = auc.loc["no past due payments"], auc.loc["weaker relation"]
    assert mix["expected"] == pytest.approx(mix["realized"], abs=0.025)
    assert mix["weighted"] == pytest.approx(mix["realized"], abs=0.04)
    assert weak["expected"] > weak["realized"] + 0.04
    assert weak["outside_range"] == 1.0


def test_bundle_pds_are_calibrated_before_use():
    # The demonstration bundle is fitted on balanced data, so its PDs are far
    # too high for a sample with a 15% default rate.
    bundle = demo_bundle(n=2000)
    reference = make_synthetic(SyntheticSpec(n=4000, base_rate=0.15, seed=5))
    current = make_synthetic(SyntheticSpec(n=4000, base_rate=0.15, seed=6))
    known = sample_performance(bundle, reference, current, COST, n_draws=100)
    rate = known.set_index("metric").loc["default_rate"]
    assert rate["expected"] == pytest.approx(0.15, abs=0.015)
    unknown = sample_performance(
        bundle, reference, current.drop(columns=TARGET), COST, n_draws=100
    )
    assert list(unknown.columns) == ["metric", "reference", "expected", "low", "high"]
    assert unknown["expected"].tolist() == known["expected"].tolist()


def test_cli_runs_the_study(tmp_path, capsys):
    argv = ["expected-performance", "--n", "1000", "--repeats", "1"]
    assert main([*argv, "--output-dir", str(tmp_path)]) == 0
    table = pd.read_csv(tmp_path / "expected_performance.csv")
    assert len(table) == len(SCENARIOS) * len(METRICS)
    assert "weaker relation" in capsys.readouterr().out
