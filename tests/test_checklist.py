import dataclasses
import json

import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.config import load_config
from credit_risk.data.schema import TARGET
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.models.persistence import load_bundle
from credit_risk.models.train import run
from credit_risk.validation.checklist import (
    SECTIONS,
    ChecklistThresholds,
    build_checklist,
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    data = out / "data.csv"
    make_synthetic(SyntheticSpec(n=3000, base_rate=0.3, seed=11)).to_csv(
        data, index=False
    )
    run(str(data), str(out), config=load_config())
    return {
        "dir": out,
        "data": data,
        "bundle": load_bundle(out / "model.joblib"),
        "dev": pd.read_csv(data),
        "holdout": pd.read_csv(out / "holdout.csv"),
        "run_info": json.loads((out / "metrics.json").read_text()),
    }


@pytest.fixture(scope="module")
def checklist(trained):
    return build_checklist(
        trained["bundle"],
        trained["dev"],
        trained["holdout"],
        run_info=trained["run_info"],
    )


def test_every_section_is_covered_and_linked_to_evidence(checklist):
    assert {i.section for i in checklist.items} == set(SECTIONS)
    codes = [i.code for i in checklist.items]
    assert len(codes) == len(set(codes)) == 11
    for item in checklist.items:
        assert item.status in {"pass", "warn", "fail", "not run"}
        if item.status != "not run":
            assert item.evidence in checklist.evidence
    text = checklist.to_markdown()
    assert "[leakage_audit.md](leakage_audit.md)" in text
    assert all(f"## {s}" in text for s in SECTIONS)


def test_clean_synthetic_run_passes_the_hard_checks(checklist):
    status = {i.code: i.status for i in checklist.items}
    assert status["CS-1"] == "pass"
    assert status["CS-2"] == "pass"
    assert status["OA-1"] == "pass"
    assert status["OM-1"] == "pass"
    # Log transforms next to their raw inputs are always flagged.
    assert status["CS-3"] == "warn"
    assert checklist.status in {"pass", "warn"}


def test_planted_leak_fails_the_checklist(trained):
    dev = trained["dev"].copy()
    dev.insert(0, "collection_flag", dev[TARGET])
    result = build_checklist(trained["bundle"], dev, trained["holdout"])
    item = next(i for i in result.items if i.code == "CS-2")
    assert item.status == "fail"
    assert result.status == "fail"
    assert "collection_flag" in result.evidence["leakage_audit.md"]


def test_shifted_scoring_sample_is_reported(trained):
    scoring = trained["holdout"].drop(columns=[TARGET]).copy()
    scoring["rev_util"] = scoring["rev_util"] * 3 + 0.5
    result = build_checklist(
        trained["bundle"], trained["dev"], trained["holdout"], scoring=scoring
    )
    items = {i.code: i for i in result.items}
    assert "scoring sample" in items["OM-1"].check
    assert items["OM-1"].status in {"warn", "fail"}
    assert items["OM-2"].status == "fail"
    assert "rev_util" in items["OM-2"].result


def test_missing_run_information_is_not_run(trained):
    bundle = dataclasses.replace(trained["bundle"], metadata={})
    result = build_checklist(bundle, trained["dev"], trained["holdout"])
    status = {i.code: i.status for i in result.items}
    assert status["OA-2"] == "not run"
    assert status["OM-3"] == "not run"


def test_changed_development_data_breaks_lineage(trained):
    dev = trained["dev"].iloc[:-10]
    result = build_checklist(
        trained["bundle"], dev, trained["holdout"], run_info=trained["run_info"]
    )
    item = next(i for i in result.items if i.code == "OM-3")
    assert item.status == "warn"
    assert "differs" in item.result


def test_thresholds_turn_values_into_failures(trained):
    strict = ChecklistThresholds(min_auc=0.99)
    result = build_checklist(
        trained["bundle"], trained["dev"], trained["holdout"], thresholds=strict
    )
    assert next(i for i in result.items if i.code == "OA-1").status == "fail"


def test_write_and_cli(trained, checklist, tmp_path):
    path = checklist.write(tmp_path / "manual")
    assert path.read_text().startswith("# Model validation checklist")
    stored = json.loads((tmp_path / "manual" / "checklist.json").read_text())
    assert len(stored) == len(checklist.items)
    for item in checklist.items:
        if item.evidence:
            assert (tmp_path / "manual" / item.evidence).exists()

    args = [
        "checklist",
        "--model",
        str(trained["dir"] / "model.joblib"),
        "--data",
        str(trained["data"]),
        "--output-dir",
        str(tmp_path / "cli"),
    ]
    assert main(args) == 0
    assert (tmp_path / "cli" / "checklist.md").exists()
    assert main(args + ["--min-auc", "0.99", "--fail-on-fail"]) == 1
