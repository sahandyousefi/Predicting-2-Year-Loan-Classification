"""JSON Schemas for the YAML files under ``configs/``.

Each file is checked against its schema when it is loaded, before any value
is used, and every violation is reported with the dotted path of the key it
concerns, so ``cost.lgd: 1.5 above 1`` points at the line to fix. A key that
is not allowed is reported with the closest allowed name. The schemas live in
``credit_risk/validation/schemas`` and are validated by
:func:`credit_risk.llm.structured.validate_schema`, which covers the subset of
JSON Schema they use.
"""

from __future__ import annotations

import difflib
import json
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

KINDS = ("config", "monitoring", "llm_budgets", "model_inventory_inputs")
FILES = {
    "default.yaml": "config",
    "monitoring.yaml": "monitoring",
    "llm_budgets.yaml": "llm_budgets",
    "model_inventory.yaml": "model_inventory_inputs",
}


class ConfigError(ValueError):
    """A configuration file that does not match its schema."""

    def __init__(self, source: str, problems: list[str]) -> None:
        self.source = source
        self.problems = problems
        super().__init__(f"{source}: " + "; ".join(problems))


@cache
def load_schema(kind: str) -> dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"unknown configuration kind '{kind}'")
    text = (
        resources.files("credit_risk.validation")
        .joinpath(f"schemas/{kind}.schema.json")
        .read_text()
    )
    return json.loads(text)


def _sub_schema(schema: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    for key in keys:
        if key in schema.get("properties", {}):
            schema = schema["properties"][key]
        elif isinstance(schema.get("additionalProperties"), dict):
            schema = schema["additionalProperties"]
        else:
            return {}
    return schema


def _describe(schema: dict[str, Any], path: str, kind: str, message: str) -> str:
    keys = [k for k in path.removeprefix("$").split(".") if k]
    where = ".".join(keys) or "(top level)"
    if kind == "additional":
        allowed = sorted(_sub_schema(schema, keys[:-1]).get("properties", {}))
        close = difflib.get_close_matches(keys[-1], allowed, n=1)
        hint = f"; did you mean '{close[0]}'?" if close else ""
        return f"{where}: unknown key{hint} (allowed: {', '.join(allowed)})"
    if kind == "required":
        return f"{where}: required key is missing"
    return f"{where}: {message}"


def config_problems(raw: Any, kind: str) -> list[str]:
    """Violations of the schema of ``kind`` by ``raw``, one line each."""
    from credit_risk.llm.structured import validate_schema

    schema = load_schema(kind)
    value = {} if raw is None else raw
    return [
        _describe(schema, e.path, e.kind, e.message)
        for e in validate_schema(value, schema)
    ]


def check_config(raw: Any, kind: str, source: str = "<config>") -> dict[str, Any]:
    """Return ``raw`` (``{}`` for an empty file) or raise :class:`ConfigError`."""
    problems = config_problems(raw, kind)
    if problems:
        raise ConfigError(source, problems)
    return raw or {}


def load_yaml(path: str | Path, kind: str) -> dict[str, Any]:
    """Read a YAML configuration file and check it against its schema."""
    path = Path(path)
    return check_config(yaml.safe_load(path.read_text()), kind, str(path))


def check_directory(directory: str | Path) -> dict[str, list[str]]:
    """Problems per known file in a ``configs`` directory."""
    out = {}
    for name, kind in FILES.items():
        path = Path(directory) / name
        if path.exists():
            out[name] = config_problems(yaml.safe_load(path.read_text()), kind)
    return out
