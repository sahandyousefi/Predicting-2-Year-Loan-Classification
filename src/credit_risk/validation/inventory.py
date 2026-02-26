"""Model inventory record generated from a training run.

Supervisory guidance on model risk management (SR 11-7) expects a firm-wide
inventory of models in use, with each model's owner, purpose, risk rating
and validation status. This module builds one inventory record per bundle.
Fields a run cannot know, such as the owner and the intended use, come from
``configs/model_inventory.yaml``; the artifact hash, lineage, features,
cut-off and performance come from the bundle, its manifest and the run's
``metrics.json``, so the record cannot drift from the model it describes.

Risk tier. Materiality and complexity are rated low, medium or high
(1 to 3) and a fully automated decision adds 1, giving a score from 2 to 7.
Scores of 6 or more are tier 1, 4 and 5 are tier 2, lower scores tier 3.
Tier 1 models are revalidated every 12 months, tier 2 every 24 and tier 3
every 36. The scale is a convention of this project, not a regulatory one.

The record is validated against ``schemas/model_inventory.schema.json`` and
then against rules a schema cannot state: the validator is independent of
the developer, the last validation is not in the future, and the due date
and overdue flag agree with the tier.
"""

from __future__ import annotations

import calendar
import json
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

from credit_risk.llm.structured import SchemaError, validate_schema
from credit_risk.models.persistence import check_file, load_bundle

INVENTORY_FILE = (
    Path(__file__).resolve().parents[3] / "configs" / "model_inventory.yaml"
)
LEVELS = {"low": 1, "medium": 2, "high": 3}
FREQUENCY_MONTHS = {1: 12, 2: 24, 3: 36}
STAGE_STATUS = {
    "staging": "validation",
    "production": "production",
    "archived": "retired",
}


def load_schema() -> dict[str, Any]:
    """The JSON Schema of an inventory record."""
    text = (
        resources.files("credit_risk.validation")
        .joinpath("schemas/model_inventory.schema.json")
        .read_text()
    )
    return json.loads(text)


def risk_tier(
    materiality: str, complexity: str, automated_decision: bool
) -> dict[str, Any]:
    """Tier from 1 (highest risk) to 3 with the score it is read from."""
    score = LEVELS[materiality] + LEVELS[complexity] + int(automated_decision)
    tier = 1 if score >= 6 else 2 if score >= 4 else 3
    return {
        "tier": tier,
        "score": score,
        "materiality": materiality,
        "complexity": complexity,
        "automated_decision": bool(automated_decision),
    }


def add_months(day: date, months: int) -> date:
    """Same day ``months`` later, clipped to the end of a shorter month."""
    index = day.month - 1 + months
    year, month = day.year + index // 12, index % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def validation_dates(last: date, tier: int, as_of: date) -> dict[str, Any]:
    months = FREQUENCY_MONTHS[tier]
    due = add_months(last, months)
    return {
        "last_validated": last.isoformat(),
        "frequency_months": months,
        "next_due": due.isoformat(),
        "overdue": as_of > due,
    }


def _performance(metrics_path: Path | None) -> dict[str, float]:
    if metrics_path is None or not metrics_path.exists():
        return {}
    report = json.loads(metrics_path.read_text())
    out = {}
    if "cv_roc_auc_mean" in report:
        out["cv_roc_auc"] = float(report["cv_roc_auc_mean"])
    for key, value in report.get("test_tuned_threshold", {}).items():
        if key != "threshold" and isinstance(value, (int, float)):
            out[f"test_{key}"] = float(value)
    return out


def build_record(
    bundle_path: str | Path,
    inputs: dict[str, Any],
    as_of: date | None = None,
    metrics_path: str | Path | None = None,
    stage: str | None = None,
) -> dict[str, Any]:
    """Inventory record for a saved bundle.

    Parameters
    ----------
    bundle_path
        Bundle saved with ``save_bundle``; it is verified before use.
    inputs
        Static fields as in ``configs/model_inventory.yaml``.
    as_of
        Date the record describes; defaults to today.
    metrics_path
        Run report; defaults to ``metrics.json`` next to the bundle.
    stage
        Registry stage, which sets the status when given.
    """
    path = Path(bundle_path)
    as_of = as_of or date.today()
    manifest = check_file(path)
    bundle = load_bundle(path)
    risk = inputs["risk"]
    tier = risk_tier(
        risk["materiality"], risk["complexity"], risk["automated_decision"]
    )
    last = date.fromisoformat(str(inputs["last_validated"]))
    metrics = Path(metrics_path) if metrics_path else path.with_name("metrics.json")
    model = bundle.model
    final = model.steps[-1][1] if hasattr(model, "steps") else model
    return {
        "schema_version": 1,
        "model_id": manifest["sha256"][:16],
        "name": inputs["name"],
        "status": STAGE_STATUS.get(stage or "", inputs.get("status", "development")),
        "owner": inputs["owner"],
        "developer": inputs["developer"],
        "validator": inputs["validator"],
        "business_line": inputs["business_line"],
        "intended_use": " ".join(str(inputs["intended_use"]).split()),
        "prohibited_uses": list(inputs.get("prohibited_uses", [])),
        "dependencies": list(inputs.get("dependencies", [])),
        "risk_tier": tier,
        "validation": validation_dates(last, tier["tier"], as_of),
        "artifact": {
            "file": path.name,
            "bundle_sha256": manifest["sha256"],
            "model_type": type(final).__name__,
            "package_version": bundle.package_version,
            "schema_fingerprint": bundle.schema_fingerprint,
            "features": list(bundle.features),
            "threshold": float(bundle.threshold),
        },
        "lineage": dict(getattr(bundle, "lineage", {}) or {}),
        "performance": _performance(metrics),
        "as_of": as_of.isoformat(),
    }


def validate_record(record: dict[str, Any]) -> list[SchemaError]:
    """Schema violations, then rule violations; an empty list means valid."""
    errors = validate_schema(record, load_schema())
    if errors:
        return errors
    names = {record[k].strip().lower() for k in ("developer", "validator")}
    if len(names) < 2:
        errors.append(
            SchemaError("$.validator", "independence", "validator is the developer")
        )
    v = record["validation"]
    last = date.fromisoformat(v["last_validated"])
    as_of = date.fromisoformat(record["as_of"])
    if last > as_of:
        errors.append(
            SchemaError(
                "$.validation.last_validated", "date", "validation after the as-of date"
            )
        )
    expected = validation_dates(last, record["risk_tier"]["tier"], as_of)
    for key in ("frequency_months", "next_due", "overdue"):
        if v[key] != expected[key]:
            errors.append(
                SchemaError(
                    f"$.validation.{key}",
                    "consistency",
                    f"{v[key]!r} does not follow from the tier and the last "
                    f"validation, expected {expected[key]!r}",
                )
            )
    tier = risk_tier(
        record["risk_tier"]["materiality"],
        record["risk_tier"]["complexity"],
        record["risk_tier"]["automated_decision"],
    )
    if tier != record["risk_tier"]:
        errors.append(
            SchemaError(
                "$.risk_tier", "consistency", "tier does not follow from the ratings"
            )
        )
    return errors


def load_inputs(path: str | Path = INVENTORY_FILE) -> dict[str, Any]:
    """Static inventory fields from YAML, checked against their schema."""
    from credit_risk.validation.config_schema import load_yaml

    return load_yaml(path, "model_inventory_inputs")


def write_record(record: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


__all__ = [
    "FREQUENCY_MONTHS",
    "add_months",
    "build_record",
    "load_inputs",
    "load_schema",
    "risk_tier",
    "validate_record",
    "validation_dates",
    "write_record",
]
