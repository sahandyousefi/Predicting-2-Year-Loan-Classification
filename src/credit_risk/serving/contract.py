"""Versioned API contract and backward-compatibility rules.

The request and response models in :mod:`credit_risk.serving.schemas` are
published as JSON Schema under a ``major.minor`` version. A snapshot of each
released version is stored in ``serving/contracts/v<version>/`` together with
example payloads, and the tests replay those payloads against the current
service.

Within a major version a change must not break an existing client:

* a request that was valid must stay valid, so no property may become
  required, change type or get a tighter bound, and none may be removed;
* a response must still carry every property that was promised, with the
  same type, so no required response property may be removed or made
  optional.

Adding an optional request property or a new response property is a minor
change. Anything else requires a new major version.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from importlib import resources
from pathlib import Path
from typing import Any

from credit_risk.serving.schemas import (
    API_SCHEMA_VERSION,
    BatchRequest,
    BatchResponse,
    ScoreRequest,
    ScoreResponse,
)

CONTRACT_DIR = "contracts"
_LOWER_BOUNDS = ("minimum", "exclusiveMinimum", "minLength", "minItems")
_UPPER_BOUNDS = ("maximum", "exclusiveMaximum", "maxLength", "maxItems")


def parse_version(version: str) -> tuple[int, int]:
    """Split ``"major.minor"`` into integers."""
    parts = version.strip().split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"schema version must look like '1.0', got '{version}'")
    return int(parts[0]), int(parts[1])


def current_contract() -> dict[str, Any]:
    """JSON Schema of every request and response model at the current version."""
    return {
        "version": API_SCHEMA_VERSION,
        "request": {
            "score": ScoreRequest.model_json_schema(),
            "batch": BatchRequest.model_json_schema(),
        },
        "response": {
            "score": ScoreResponse.model_json_schema(mode="serialization"),
            "batch": BatchResponse.model_json_schema(mode="serialization"),
        },
    }


def contract_root() -> Path:
    return Path(str(resources.files("credit_risk.serving") / CONTRACT_DIR))


def stored_versions(root: Path | None = None) -> list[str]:
    """Versions with a stored contract, oldest first."""
    base = root or contract_root()
    versions = [p.name[1:] for p in base.glob("v*") if (p / "contract.json").exists()]
    return sorted(versions, key=parse_version)


def load_contract(version: str, root: Path | None = None) -> dict[str, Any]:
    path = (root or contract_root()) / f"v{version}" / "contract.json"
    return json.loads(path.read_text())


def example_payloads(
    version: str, root: Path | None = None
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stored example requests of a version as ``(endpoint, payload)`` pairs.

    The endpoint is the file name prefix: ``score_*.json`` or ``batch_*.json``.
    """
    folder = (root or contract_root()) / f"v{version}" / "examples"
    for path in sorted(folder.glob("*.json")):
        yield path.stem.split("_", 1)[0], json.loads(path.read_text())


def write_contract(root: Path | None = None) -> Path:
    """Store the current contract under its version and return the path."""
    folder = (root or contract_root()) / f"v{API_SCHEMA_VERSION}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "contract.json"
    path.write_text(json.dumps(current_contract(), indent=2, sort_keys=True) + "\n")
    return path


def _resolve(node: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    ref = node.get("$ref")
    if ref is None:
        return node
    name = ref.rsplit("/", 1)[-1]
    return _resolve(schema["$defs"][name], schema)


def _types(node: dict[str, Any], schema: dict[str, Any]) -> set[str]:
    node = _resolve(node, schema)
    if "anyOf" in node:
        out: set[str] = set()
        for option in node["anyOf"]:
            out |= _types(option, schema)
        return out
    kind = node.get("type")
    if kind is None:
        return {"object"} if "properties" in node else {"any"}
    found = set(kind) if isinstance(kind, list) else {kind}
    # An integer is a valid number, so widening integer to number is safe.
    if "number" in found:
        found.add("integer")
    return found


def _compare_request(
    old: dict[str, Any],
    new: dict[str, Any],
    old_root: dict[str, Any],
    new_root: dict[str, Any],
    path: str,
) -> list[str]:
    old, new = _resolve(old, old_root), _resolve(new, new_root)
    issues: list[str] = []
    old_types, new_types = _types(old, old_root), _types(new, new_root)
    if "any" not in new_types and not old_types <= new_types:
        lost = sorted(old_types - new_types)
        issues.append(f"{path}: no longer accepts type {', '.join(lost)}")
    for key in _LOWER_BOUNDS:
        if key in new and (key not in old or new[key] > old[key]):
            issues.append(f"{path}: {key} tightened to {new[key]}")
    for key in _UPPER_BOUNDS:
        if key in new and (key not in old or new[key] < old[key]):
            issues.append(f"{path}: {key} tightened to {new[key]}")
    if "enum" in old and "enum" in new:
        removed = [v for v in old["enum"] if v not in new["enum"]]
        if removed:
            issues.append(f"{path}: enum values removed {removed}")
    old_props = old.get("properties", {})
    new_props = new.get("properties", {})
    for name in old_props:
        if name not in new_props:
            issues.append(f"{path}.{name}: property removed")
        else:
            issues += _compare_request(
                old_props[name], new_props[name], old_root, new_root, f"{path}.{name}"
            )
    for name in set(new.get("required", [])) - set(old.get("required", [])):
        issues.append(f"{path}.{name}: became required")
    if "items" in old and "items" in new:
        issues += _compare_request(
            old["items"], new["items"], old_root, new_root, f"{path}[]"
        )
    return issues


def _compare_response(
    old: dict[str, Any],
    new: dict[str, Any],
    old_root: dict[str, Any],
    new_root: dict[str, Any],
    path: str,
) -> list[str]:
    old, new = _resolve(old, old_root), _resolve(new, new_root)
    issues: list[str] = []
    old_types, new_types = _types(old, old_root), _types(new, new_root)
    if not new_types <= old_types | {"any"}:
        added = sorted(new_types - old_types)
        issues.append(f"{path}: may now return type {', '.join(added)}")
    new_props = new.get("properties", {})
    for name in old.get("required", []):
        if name not in new_props:
            issues.append(f"{path}.{name}: property removed")
        elif name not in new.get("required", []):
            issues.append(f"{path}.{name}: no longer guaranteed")
    for name, old_prop in old.get("properties", {}).items():
        if name in new_props:
            issues += _compare_response(
                old_prop, new_props[name], old_root, new_root, f"{path}.{name}"
            )
    if "items" in old and "items" in new:
        issues += _compare_response(
            old["items"], new["items"], old_root, new_root, f"{path}[]"
        )
    return issues


def breaking_changes(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Changes from contract ``old`` to ``new`` that would break a client.

    Parameters
    ----------
    old, new
        Contracts in the format of :func:`current_contract`.

    Returns
    -------
    list of str
        One line per breaking change, empty when ``new`` is backward
        compatible with ``old``.
    """
    issues: list[str] = []
    for name, schema in old["request"].items():
        if name not in new["request"]:
            issues.append(f"request {name}: endpoint removed")
            continue
        target = new["request"][name]
        issues += _compare_request(schema, target, schema, target, f"request.{name}")
    for name, schema in old["response"].items():
        if name not in new["response"]:
            issues.append(f"response {name}: endpoint removed")
            continue
        target = new["response"][name]
        issues += _compare_response(schema, target, schema, target, f"response.{name}")
    return issues


def check_compatible(version: str) -> None:
    """Raise ``ValueError`` when a requested version cannot be served.

    A client may send any version with the server's major version and a minor
    version up to the server's, since minor versions only add optional fields.
    """
    major, minor = parse_version(version)
    server_major, server_minor = parse_version(API_SCHEMA_VERSION)
    if major != server_major:
        raise ValueError(
            f"schema version {version} is not supported; this service implements "
            f"major version {server_major} ({API_SCHEMA_VERSION})"
        )
    if minor > server_minor:
        raise ValueError(
            f"schema version {version} is newer than this service "
            f"({API_SCHEMA_VERSION})"
        )
