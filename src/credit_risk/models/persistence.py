"""Saving and loading model bundles with integrity checks.

``save_bundle`` writes the bundle with joblib and a manifest next to it,
``<name>.manifest.json``, holding the SHA-256 hash and size of the bundle
file, the package version, the input schema version and fingerprint, the
feature list and the data lineage of :mod:`credit_risk.models.lineage`.
``load_bundle`` checks, in this order:

1. the manifest exists and the file's hash and size match it. This happens
   before unpickling, because loading a pickle runs code and a modified file
   must never reach that step;
2. the bundle's package version has the same major and minor version as the
   installed package;
3. the bundle's schema fingerprint equals the current one;
4. the features are known model inputs, the explanation background has
   exactly those columns, and the threshold lies in (0, 1);
5. the manifest agrees with the loaded bundle, lineage included.

The hash detects corruption and unrecorded changes, not a deliberate
replacement of both files. When a signing key is set in
``CREDIT_RISK_SIGNING_KEY``, the manifest also carries an HMAC-SHA256 of its
canonical JSON, and loading refuses a bundle whose manifest is unsigned,
signed with another key or changed after signing. Replacing a bundle then
requires the key, not only write access to the files.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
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
    lineage: dict[str, Any] = field(default_factory=dict)


class BundleIntegrityError(RuntimeError):
    """Raised when a bundle fails a check on load."""


KEY_ENV = "CREDIT_RISK_SIGNING_KEY"
REQUIRE_ENV = "CREDIT_RISK_REQUIRE_SIGNED"
MIN_KEY_BYTES = 32


def signing_key(key: bytes | str | None = None) -> bytes | None:
    """The signing key: ``key`` if given, else the environment, else ``None``.

    Keys shorter than 32 bytes are refused, since HMAC is only as strong as
    its key.
    """
    raw = key if key is not None else os.environ.get(KEY_ENV)
    if raw is None or raw == "":
        return None
    value = raw.encode() if isinstance(raw, str) else raw
    if len(value) < MIN_KEY_BYTES:
        raise ValueError(f"signing key must have at least {MIN_KEY_BYTES} bytes")
    return value


def new_signing_key() -> str:
    """A random 256-bit key as 64 hex characters."""
    return secrets.token_hex(MIN_KEY_BYTES)


def key_id(key: bytes) -> str:
    """Short public identifier of a key, so a rotated key is named in errors."""
    return hashlib.sha256(b"key-id:" + key).hexdigest()[:8]


def _canonical(manifest: dict[str, Any]) -> bytes:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def sign_manifest(manifest: dict[str, Any], key: bytes) -> dict[str, Any]:
    """Return the manifest with an HMAC-SHA256 signature over its content."""
    mac = hmac.new(key, _canonical(manifest), hashlib.sha256).hexdigest()
    signature = {"algorithm": "HMAC-SHA256", "key_id": key_id(key), "value": mac}
    return {**manifest, "signature": signature}


def verify_signature(manifest: dict[str, Any], key: bytes) -> list[str]:
    """Problems with the manifest signature under ``key``; empty when valid."""
    signature = manifest.get("signature")
    if not isinstance(signature, dict):
        return ["manifest is not signed"]
    if signature.get("algorithm") != "HMAC-SHA256":
        return [f"unsupported signature algorithm {signature.get('algorithm')}"]
    if signature.get("key_id") != key_id(key):
        return [
            f"manifest signed with key {signature.get('key_id')}, "
            f"configured key is {key_id(key)}"
        ]
    expected = hmac.new(key, _canonical(manifest), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, str(signature.get("value", ""))):
        return ["manifest signature does not match its content"]
    return []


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
        "lineage": dict(getattr(bundle, "lineage", {}) or {}),
    }


def save_bundle(
    bundle: ModelBundle, path: str | Path, key: bytes | str | None = None
) -> Path:
    """Write the bundle and its manifest; returns the bundle path.

    The manifest is signed when a key is given or set in the environment.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    manifest = _manifest(bundle, path)
    secret = signing_key(key)
    if secret is not None:
        manifest = sign_manifest(manifest, secret)
    manifest_path(path).write_text(json.dumps(manifest, indent=2))
    return path


def resign_bundle(path: str | Path, key: bytes | str | None = None) -> str:
    """Sign the manifest of an existing bundle, for example after a key rotation.

    The file is checked against the manifest first, so a modified bundle is
    never signed. Returns the key id.
    """
    path = Path(path)
    manifest = check_file(path, key=b"", require_signature=False)
    secret = signing_key(key)
    if secret is None:
        raise ValueError(f"no signing key given and {KEY_ENV} is not set")
    manifest_path(path).write_text(
        json.dumps(sign_manifest(manifest, secret), indent=2)
    )
    return key_id(secret)


def _minor(version: str) -> tuple[str, ...]:
    return tuple(version.split(".")[:2])


def check_file(
    path: Path, key: bytes | str | None = None, require_signature: bool | None = None
) -> dict[str, Any]:
    """Compare the bundle file with its manifest before it is unpickled.

    With a signing key (argument or environment), the manifest signature is
    verified first and an unsigned manifest is refused. ``key=b""`` skips
    signature checks. ``require_signature=True`` refuses to proceed without
    a key; by default it is read from ``CREDIT_RISK_REQUIRE_SIGNED=1``, so a
    service cannot fall back to unsigned bundles when its key is missing.
    """
    secret = None if key == b"" else signing_key(key)
    if require_signature is None:
        require_signature = os.environ.get(REQUIRE_ENV) == "1"
    if require_signature and secret is None:
        raise BundleIntegrityError(
            f"a signed bundle is required but no key is set in {KEY_ENV}"
        )
    mpath = manifest_path(path)
    if not mpath.exists():
        raise BundleIntegrityError(
            f"no manifest for {path.name}; save the bundle with save_bundle, or "
            "load with verify=False only if the file comes from a trusted source"
        )
    manifest = json.loads(mpath.read_text())
    if secret is not None:
        problems = verify_signature(manifest, secret)
        if problems:
            raise BundleIntegrityError(f"{path.name}: " + "; ".join(problems))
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
    path: str | Path,
    verify: bool = True,
    allow_version_mismatch: bool = False,
    key: bytes | str | None = None,
) -> ModelBundle:
    """Load a bundle and check its integrity and compatibility.

    Raises ``BundleIntegrityError`` on the first failed step. ``verify=False``
    skips the manifest and compatibility checks and is meant for bundles
    from a trusted source that predate manifests. When a signing key is set,
    the manifest signature is verified before anything else.
    """
    path = Path(path)
    if not verify:
        return _unpickle(path)
    manifest = check_file(path, key=key)
    bundle = _unpickle(path)
    problems = check_bundle(bundle, allow_version_mismatch)
    for key in ("package_version", "schema_fingerprint", "features"):
        if manifest.get(key) != getattr(bundle, key, None):
            problems.append(f"manifest {key} does not match the bundle")
    # Manifests written before lineage existed carry no record to compare.
    if "lineage" in manifest and manifest["lineage"] != getattr(bundle, "lineage", {}):
        problems.append("manifest lineage does not match the bundle")
    if problems:
        raise BundleIntegrityError(f"{path.name}: " + "; ".join(problems))
    return bundle
