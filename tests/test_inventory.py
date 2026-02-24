import copy
import json
from datetime import date

import pytest

from credit_risk.cli import main
from credit_risk.config import load_config
from credit_risk.llm.structured import validate_schema
from credit_risk.models.bundle_registry import BundleRegistry
from credit_risk.models.lineage import build_lineage
from credit_risk.models.persistence import save_bundle
from credit_risk.serving.app_logic import demo_bundle
from credit_risk.validation.inventory import (
    add_months,
    build_record,
    load_inputs,
    load_schema,
    risk_tier,
    validate_record,
    validation_dates,
)

AS_OF = date(2026, 2, 24)


@pytest.fixture(scope="module")
def bundle_path(tmp_path_factory):
    root = tmp_path_factory.mktemp("inventory")
    bundle = demo_bundle(n=1200)
    bundle.lineage = build_lineage(bundle.background, load_config())
    path = save_bundle(bundle, root / "model.joblib")
    metrics = {
        "cv_roc_auc_mean": 0.81,
        "test_tuned_threshold": {"threshold": 0.3, "roc_auc": 0.8, "f1": 0.4},
    }
    (root / "metrics.json").write_text(json.dumps(metrics))
    return path


@pytest.fixture(scope="module")
def record(bundle_path):
    return build_record(bundle_path, load_inputs(), AS_OF)


def test_risk_tier_scale():
    assert risk_tier("high", "medium", True)["tier"] == 1
    assert risk_tier("high", "high", False)["tier"] == 1
    assert risk_tier("medium", "medium", False) == {
        "tier": 2,
        "score": 4,
        "materiality": "medium",
        "complexity": "medium",
        "automated_decision": False,
    }
    assert risk_tier("low", "medium", True)["tier"] == 2
    assert risk_tier("low", "low", True)["tier"] == 3


def test_validation_dates():
    assert add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)
    v = validation_dates(date(2025, 1, 10), 1, date(2026, 2, 24))
    assert v["next_due"] == "2026-01-10" and v["overdue"]
    assert not validation_dates(date(2025, 1, 10), 2, AS_OF)["overdue"]


def test_record_is_built_from_the_run(record, bundle_path):
    assert validate_record(record) == []
    assert record["model_id"] == record["artifact"]["bundle_sha256"][:16]
    assert record["artifact"]["model_type"] == "LogisticRegression"
    assert record["performance"] == {
        "cv_roc_auc": 0.81,
        "test_roc_auc": 0.8,
        "test_f1": 0.4,
    }
    assert record["risk_tier"]["tier"] == 1
    assert record["validation"]["next_due"] == "2027-02-14"
    assert record["lineage"]["data_rows"] == 500
    assert "  " not in record["intended_use"]


def test_schema_rejects_malformed_records(record):
    schema = load_schema()
    broken = copy.deepcopy(record)
    broken["status"] = "live"
    broken["artifact"]["bundle_sha256"] = "xyz"
    del broken["owner"]
    broken["extra"] = 1
    kinds = {e.kind for e in validate_schema(broken, schema)}
    assert kinds == {"enum", "pattern", "required", "additional"}
    broken = copy.deepcopy(record)
    broken["performance"]["auc"] = "high"
    assert [e.path for e in validate_record(broken)] == ["$.performance.auc"]


def test_rules_beyond_the_schema(record):
    same = copy.deepcopy(record)
    same["validator"] = same["developer"].upper()
    assert [e.kind for e in validate_record(same)] == ["independence"]
    future = copy.deepcopy(record)
    future["validation"]["last_validated"] = "2026-03-01"
    kinds = [e.kind for e in validate_record(future)]
    assert kinds[0] == "date" and "consistency" in kinds
    stale = copy.deepcopy(record)
    stale["validation"]["next_due"] = "2028-02-14"
    assert [e.path for e in validate_record(stale)] == ["$.validation.next_due"]
    tier = copy.deepcopy(record)
    tier["risk_tier"]["tier"] = 3
    assert "$.risk_tier" in [e.path for e in validate_record(tier)]


def test_registry_stage_sets_status(bundle_path, tmp_path, capsys):
    registry = BundleRegistry(tmp_path / "registry")
    bundle_id = registry.register(bundle_path)
    record = build_record(
        registry.path(bundle_id), load_inputs(), AS_OF, stage="staging"
    )
    assert record["status"] == "validation"
    assert record["performance"] == {}
    registry.transition(bundle_id, "production", "approved")
    assert (
        main(
            [
                "inventory",
                bundle_id[:8],
                "--registry",
                str(registry.root),
                "--as-of",
                "2026-02-24",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "production"


def test_cli_writes_and_checks(bundle_path, tmp_path, capsys):
    out = tmp_path / "inventory.json"
    args = ["inventory", str(bundle_path), "--as-of", "2026-02-24"]
    assert main([*args, "--output", str(out)]) == 0
    assert json.loads(out.read_text())["as_of"] == "2026-02-24"
    assert main(["inventory", str(out), "--check"]) == 0
    record = json.loads(out.read_text())
    record["validator"] = record["developer"]
    out.write_text(json.dumps(record))
    capsys.readouterr()
    assert main(["inventory", str(out), "--check"]) == 1
    assert "validator is the developer" in capsys.readouterr().err
