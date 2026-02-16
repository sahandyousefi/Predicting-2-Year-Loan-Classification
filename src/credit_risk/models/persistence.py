"""Saving and loading model bundles with integrity checks.

``save_bundle`` writes the bundle with joblib and a manifest next to it,
``<name>.manifest.json``, holding the SHA-256 hash and size of the bundle
file, the package version, the input schema version and fingerprint, and the
feature list. ``load_bundle`` checks, in this order:

1. the manifest exists and the file's hash and size match it. This happens
   before unpickling, because loading a pickle runs code and a modified file
   must never reach that step;
2. the bundle's package version has the same major and minor version as the
   installed package;
3. the bundle's schema fingerprint equals the current one;
4. the features are known model inputs, the explanation background has
   exactly those columns, and the threshold lies in (0, 1);
5. the manifest agrees with the loaded bundle.

The hash detects corruption and unrecorded changes, not a deliberate
replacement of both files; that requires signing the manifest or storing
hashes in a separate registry.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from credit_risk import __version__
from credit_risk.data.schema import SCHEMA_VERSION, schema_fingerprint
from credit_risk.features.engineering import FEATURE_COLUMNS


@dataclass
class ModelBundle:
    """Everything needed to score and explain new applicants."""

    model: Any
    features: list[str]
    threshold: float
    background: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)
    package_version: str = __version__
    schema_version: int = SCHEMA_VERSION
    schema_fingerprint: str = field(default_factory=schema_fingerprint)


class BundleIntegrityError(RuntimeError):
    """Raised when a bundle fails a check on load."""


def manifest_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".manifest.json")


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest(bundle: ModelBundle, path: Path) -> dict[str, Any]:
    return {
        "file": path.name,
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
        "package_version": bundle.package_version,
        "schema_version": bundle.schema_version,
        "schema_fingerprint": bundle.schema_fingerprint,
        "features": list(bundle.features),
        "threshold": float(bundle.threshold),
    }


def save_bundle(bundle: ModelBundle, path: str | Path) -> Path:
    """Write the bundle and its manifest; returns the bundle path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    manifest_path(path).write_text(json.dumps(_manifest(bundle, path), indent=2))
    return path


def _minor(version: str) -> tuple[str, ...]:
    return tuple(version.split(".")[:2])


def check_file(path: Path) -> dict[str, Any]:
    """Compare the bundle file with its manifest before it is unpickled."""
    mpath = manifest_path(path)
    if not mpath.exists():
        raise BundleIntegrityError(
            f"no manifest for {path.name}; save the bundle with save_bundle, or "
            "load with verify=False only if the file comes from a trusted source"
        )
    manifest = json.loads(mpath.read_text())
    if path.stat().st_size != manifest.get("size_bytes"):
        raise BundleIntegrityError(f"{path.name}: size differs from the manifest")
    if file_sha256(path) != manifest.get("sha256"):
        raise BundleIntegrityError(f"{path.name}: SHA-256 differs from the manifest")
    return manifest


def check_bundle(
    bundle: ModelBundle, allow_version_mismatch: bool = False
) -> list[str]:
    """Problems with a loaded bundle; an empty list means it can be used."""
    problems = []
    version = getattr(bundle, "package_version", "unknown")
    if not allow_version_mismatch and _minor(version) != _minor(__version__):
        problems.append(f"bundle built with package {version}, installed {__version__}")
    fingerprint = getattr(bundle, "schema_fingerprint", None)
    if fingerprint != schema_fingerprint():
        problems.append(
            f"input schema differs: bundle schema version "
            f"{getattr(bundle, 'schema_version', 'unknown')}, current {SCHEMA_VERSION}"
        )
    unknown = sorted(set(bundle.features) - set(FEATURE_COLUMNS))
    if unknown:
        problems.append(f"features not produced by the pipeline: {unknown}")
    if list(bundle.background.columns) != list(bundle.features):
        problems.append("background columns differ from the feature list")
    if not 0.0 < float(bundle.threshold) < 1.0:
        problems.append(f"threshold {bundle.threshold} outside (0, 1)")
    return problems


def _unpickle(path: Path) -> ModelBundle:
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"{path} does not contain a ModelBundle")
    return bundle


def load_bundle(
    path: str | Path, verify: bool = True, allow_version_mismatch: bool = False
) -> ModelBundle:
    """Load a bundle and check its integrity and compatibility.

    Raises ``BundleIntegrityError`` on the first failed step. ``verify=False``
    skips the manifest and compatibility checks and is meant for bundles
    from a trusted source that predate manifests.
    """
    path = Path(path)
    if not verify:
        return _unpickle(path)
    manifest = check_file(path)
    bundle = _unpickle(path)
    problems = check_bundle(bundle, allow_version_mismatch)
    for key in ("package_version", "schema_fingerprint", "features"):
        if manifest.get(key) != getattr(bundle, key, None):
            problems.append(f"manifest {key} does not match the bundle")
    if problems:
        raise BundleIntegrityError(f"{path.name}: " + "; ".join(problems))
    return bundle
