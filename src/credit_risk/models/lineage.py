"""Data lineage of a model bundle.

A lineage record ties a bundle to the inputs that produced it:

* ``data_sha256``: SHA-256 over the column names and the row hashes of the
  training frame as loaded, so the same file read by the same loader gives
  the same value and any changed cell, row order or column name does not;
* ``config_sha256``: SHA-256 of the configuration serialized as canonical
  JSON;
* ``source_revision`` and ``source_dirty``: the git commit of the package
  source and whether tracked files had uncommitted changes. Where the source
  is not a git checkout, as in a container image, the revision is read from
  ``CREDIT_RISK_SOURCE_REVISION`` and ``source_dirty`` is ``None``.

The record is written into the bundle and its manifest, so it is covered by
the manifest hash and, when a key is set, by the signature. It establishes
which data a bundle claims to come from; checking that claim needs the data,
which :func:`verify_lineage` compares against it.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import pandas as pd

REVISION_ENV = "CREDIT_RISK_SOURCE_REVISION"
LINEAGE_KEYS = (
    "data_sha256",
    "data_rows",
    "data_columns",
    "config_sha256",
    "source_revision",
    "source_dirty",
)


def frame_sha256(df: pd.DataFrame) -> str:
    """Content hash of a frame: column names, dtypes and values, in order."""
    digest = hashlib.sha256()
    header = [[str(c), str(t)] for c, t in df.dtypes.items()]
    digest.update(json.dumps(header).encode())
    digest.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def config_sha256(config: Any) -> str:
    """SHA-256 of a configuration dataclass or mapping as canonical JSON."""
    if is_dataclass(config) and not isinstance(config, type):
        config = asdict(config)
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _git(*args: str, cwd: Path) -> str:
    out = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def source_revision(path: str | Path | None = None) -> tuple[str | None, bool | None]:
    """Commit and dirty flag of the source tree holding ``path``.

    Defaults to the directory of this package. The environment variable
    takes precedence, since an image built from a commit has no git metadata.
    """
    env = os.environ.get(REVISION_ENV)
    if env:
        return env, None
    cwd = Path(path) if path is not None else Path(__file__).resolve().parent
    try:
        revision = _git("rev-parse", "HEAD", cwd=cwd)
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no", cwd=cwd))
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return revision, dirty


def build_lineage(data: pd.DataFrame, config: Any) -> dict[str, Any]:
    """Lineage record for a bundle trained on ``data`` with ``config``."""
    revision, dirty = source_revision()
    return {
        "data_sha256": frame_sha256(data),
        "data_rows": int(len(data)),
        "data_columns": int(data.shape[1]),
        "config_sha256": config_sha256(config),
        "source_revision": revision,
        "source_dirty": dirty,
    }


def verify_lineage(
    lineage: dict[str, Any] | None,
    data: pd.DataFrame | None = None,
    config: Any | None = None,
) -> list[str]:
    """Differences between a lineage record and the given data and config.

    Only the inputs that are passed are compared; an empty list means they
    match. A bundle without a lineage record cannot be checked.
    """
    if not lineage:
        return ["bundle has no lineage record"]
    problems = []
    if data is not None:
        if len(data) != lineage.get("data_rows"):
            problems.append(
                f"data has {len(data)} rows, bundle was trained on "
                f"{lineage.get('data_rows')}"
            )
        if frame_sha256(data) != lineage.get("data_sha256"):
            problems.append("data hash differs from the training data")
    if config is not None and config_sha256(config) != lineage.get("config_sha256"):
        problems.append("configuration hash differs from the training configuration")
    return problems


def describe(lineage: dict[str, Any] | None) -> str:
    """One line for reports, with hashes shortened to 12 characters."""
    if not lineage:
        return "lineage: none"
    revision = lineage.get("source_revision")
    source = str(revision)[:12] if revision else "unknown"
    if lineage.get("source_dirty"):
        source += " with uncommitted changes"
    return (
        f"lineage: data {str(lineage.get('data_sha256'))[:12]} "
        f"({lineage.get('data_rows')} rows), "
        f"config {str(lineage.get('config_sha256'))[:12]}, source {source}"
    )
