import json

import numpy as np
import pytest

from credit_risk.cli import main
from credit_risk.data.schema import TARGET
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.models.persistence import save_bundle
from credit_risk.monitoring.job import (
    AlertThresholds,
    ece_noise_floor,
    grade,
    run_monitoring,
)
from credit_risk.serving.app_logic import demo_bundle


@pytest.fixture(scope="module")
def bundle():
    return demo_bundle(n=4000, seed=0)


@pytest.fixture(scope="module")
def reference():
    return make_synthetic(SyntheticSpec(n=3000, seed=1))


def statuses(report):
    return dict(zip(report.table()["name"], report.table()["status"]))


def test_grade_directions():
    assert grade(0.05, 0.1, 0.25) == "green"
    assert grade(0.1, 0.1, 0.25) == "amber"
    assert grade(0.3, 0.1, 0.25) == "red"
    assert grade(0.2, 0.05, 0.01, lower_is_worse=True) == "green"
    assert grade(0.005, 0.05, 0.01, lower_is_worse=True) == "red"


def test_same_population_is_green(bundle, reference):
    current = make_synthetic(SyntheticSpec(n=3000, seed=2))
    report = run_monitoring(bundle, reference, current)
    assert report.status == "green", report.table()


def test_input_shift_is_red_and_named(bundle, reference):
    current = make_synthetic(SyntheticSpec(n=3000, seed=2))
    current["rev_util"] = current["rev_util"] * 3
    report = run_monitoring(bundle, reference, current)
    row = report.table().set_index("name").loc["max_input_psi"]
    assert row["status"] == "red" and "rev_util" in row["detail"]
    assert report.status == "red"


def test_change_in_default_rate_is_caught_by_calibration(bundle, reference):
    current = make_synthetic(SyntheticSpec(n=3000, base_rate=0.7, seed=2))
    s = statuses(run_monitoring(bundle, reference, current))
    assert s["ece_excess"] == "red" and s["oe_ratio"] != "green"


def test_without_outcomes_only_stability_runs(bundle, reference):
    current = make_synthetic(SyntheticSpec(n=1000, seed=3)).drop(columns=[TARGET])
    report = run_monitoring(bundle, reference, current)
    s = statuses(report)
    assert s["ece_excess"] == s["auc_drop"] == "not run"
    assert report.reliability is None and report.status != "not run"


def test_noise_floor_matches_a_calibrated_sample():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.6, 3000)
    from credit_risk.evaluation.calibration import expected_calibration_error

    observed = [expected_calibration_error(rng.random(3000) < p, p) for _ in range(50)]
    assert ece_noise_floor(p) == pytest.approx(np.mean(observed), rel=0.15)


def test_thresholds_from_yaml(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text("input_psi: [0.05, 0.2]\nmin_outcomes: 10\n")
    t = AlertThresholds.from_yaml(path)
    assert t.input_psi == (0.05, 0.2) and t.min_outcomes == 10
    assert AlertThresholds.from_yaml("configs/monitoring.yaml") == AlertThresholds()
    path.write_text("psi: [0.1, 0.2]\n")
    with pytest.raises(ValueError, match="unknown"):
        AlertThresholds.from_yaml(path)


def test_report_files_and_cli_exit_codes(bundle, reference, tmp_path):
    model = save_bundle(bundle, tmp_path / "model.joblib")
    ref, cur = tmp_path / "ref.csv", tmp_path / "cur.csv"
    reference.to_csv(ref, index=False)
    shifted = make_synthetic(SyntheticSpec(n=2000, seed=4))
    shifted["late_90"] = shifted["late_90"] + 2
    shifted.to_csv(cur, index=False)
    out = tmp_path / "monitoring"
    args = ["monitor", str(ref), str(cur), "--model", str(model)]
    assert main([*args, "--output-dir", str(out)]) == 1
    assert main([*args, "--fail-on", "none"]) == 0
    data = json.loads((out / "monitoring.json").read_text())
    assert data["status"] == "red"
    assert {"monitoring.md", "drift.csv", "reliability.csv"} <= {
        p.name for p in out.iterdir()
    }
    assert "Overall status: **red**" in (out / "monitoring.md").read_text()
