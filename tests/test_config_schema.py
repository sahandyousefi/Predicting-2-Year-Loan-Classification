import json
from pathlib import Path

import pytest
import yaml

from credit_risk.config import load_config
from credit_risk.llm.cache import load_budgets
from credit_risk.llm.structured import validate_schema
from credit_risk.monitoring.job import AlertThresholds
from credit_risk.validation.config_schema import (
    FILES,
    KINDS,
    ConfigError,
    check_config,
    check_directory,
    config_problems,
    load_schema,
)
from credit_risk.validation.inventory import load_inputs

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_every_config_file_has_a_schema_and_passes():
    names = {p.name for p in CONFIGS.glob("*.yaml")}
    assert names == set(FILES)
    assert check_directory(CONFIGS) == {name: [] for name in FILES}


@pytest.mark.parametrize("kind", KINDS)
def test_schemas_are_strict_json_objects(kind):
    schema = load_schema(kind)
    assert schema["$schema"].startswith("https://json-schema.org/")
    assert schema["type"] == "object" and "description" in schema
    json.dumps(schema)


@pytest.mark.parametrize(
    ("raw", "kind", "expected"),
    [
        ({"cost": {"lgd": 1.5}}, "config", "cost.lgd: 1.5 above 1"),
        ({"data": {"test_size": 0}}, "config", "data.test_size: 0 not above 0"),
        ({"model": {"cv_folds": 2.5}}, "config", "model.cv_folds: expected integer"),
        (
            {"cost": {"lgdd": 0.4}},
            "config",
            "cost.lgdd: unknown key; did you mean 'lgd'",
        ),
        ({"modle": {}}, "config", "modle: unknown key; did you mean 'model'"),
        ({"input_psi": [0.1]}, "monitoring", "input_psi: fewer than 2 items"),
        ({"hl_pvalue": [0.01, 2]}, "monitoring", "hl_pvalue[1]: 2 above 1"),
        (
            {"policy_qa": {"max_calls": 0}},
            "llm_budgets",
            "policy_qa.max_calls: 0 below 1",
        ),
        (
            {"policy_qa": {"max_cost": -1}},
            "llm_budgets",
            "policy_qa.max_cost: -1 not above 0",
        ),
    ],
)
def test_problems_name_the_offending_key(raw, kind, expected):
    problems = config_problems(raw, kind)
    assert any(p.startswith(expected) for p in problems), problems


def test_missing_required_inventory_field_is_named():
    raw = yaml.safe_load((CONFIGS / "model_inventory.yaml").read_text())
    del raw["risk"]["materiality"]
    raw["status"] = "live"
    problems = config_problems(raw, "model_inventory_inputs")
    assert "risk.materiality: required key is missing" in problems
    assert any(p.startswith("status: 'live' not in") for p in problems)


def test_empty_file_is_valid_and_defaults_apply(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("")
    assert check_config(None, "config") == {}
    assert load_config(path).cost.lgd == 0.45


@pytest.mark.parametrize(
    ("name", "content", "loader", "key"),
    [
        ("c.yaml", {"cost": {"lgd": 2}}, load_config, "cost.lgd"),
        ("m.yaml", {"auc_drop": [0.03, "x"]}, AlertThresholds.from_yaml, "auc_drop[1]"),
        ("b.yaml", {"policy_qa": {"max_cal": 5}}, load_budgets, "policy_qa.max_cal"),
        ("i.yaml", {"name": "x"}, load_inputs, "owner"),
    ],
)
def test_loaders_reject_invalid_files(tmp_path, name, content, loader, key):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(content))
    with pytest.raises(ConfigError) as info:
        loader(path)
    assert str(path) in str(info.value)
    assert any(p.startswith(key) for p in info.value.problems)


def test_exclusive_bounds():
    schema = {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}
    assert validate_schema(0.5, schema) == []
    assert [e.kind for e in validate_schema(1, schema)] == ["range"]
