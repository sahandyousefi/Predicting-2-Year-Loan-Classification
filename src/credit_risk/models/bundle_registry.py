"""Local model registry with stages, keyed by the bundle's content hash.

A registry is a directory::

    <root>/registry.json                 index of bundles and stage history
    <root>/bundles/<id>/model.joblib     registered copy of the bundle
    <root>/bundles/<id>/model.joblib.manifest.json

The id is the first 16 hex digits of the bundle file's SHA-256, so the same
bundle is registered once and an id always names the same bytes. Each bundle
is in one stage: ``staging`` when registered, ``production`` after promotion
and ``archived`` when retired. At most one bundle is in production; promoting
another archives the previous one. Every transition is appended to the
history with a reason.

Loading through the registry checks the file against the full hash stored in
the index, which lives apart from the bundle and its manifest, in addition
to the manifest checks of :func:`load_bundle`. Replacing a bundle therefore
requires changing the index as well.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from credit_risk.models.persistence import (
    BundleIntegrityError,
    ModelBundle,
    check_file,
    file_sha256,
    load_bundle,
    manifest_path,
    resign_bundle,
)

STAGES = ("staging", "production", "archived")
TRANSITIONS = {
    "staging": {"production", "archived"},
    "production": {"archived"},
    "archived": {"staging"},
}
ID_LENGTH = 16


class RegistryError(RuntimeError):
    """Raised for an unknown bundle or a transition that is not allowed."""


class BundleRegistry:
    def __init__(
        self,
        root: str | Path,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = Path(root)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.index_path = self.root / "registry.json"

    def _read(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"bundles": {}, "history": []}
        return json.loads(self.index_path.read_text())

    def _write(self, index: dict[str, Any]) -> None:
        # Write then rename, so a crash never leaves a half-written index.
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(index, indent=2, sort_keys=True))
        os.replace(tmp, self.index_path)

    def _now(self) -> str:
        return self.clock().isoformat()

    def resolve_id(self, ref: str) -> str:
        """Full id for an id prefix of at least six characters."""
        bundles = self._read()["bundles"]
        if len(ref) < 6:
            raise RegistryError("a bundle id prefix needs at least six characters")
        matches = [b for b in bundles if b.startswith(ref)]
        if len(matches) != 1:
            raise RegistryError(
                f"'{ref}' matches {len(matches)} bundles; give a longer prefix"
            )
        return matches[0]

    def register(
        self, path: str | Path, note: str = "", metrics: dict[str, float] | None = None
    ) -> str:
        """Copy a saved bundle into the registry in the staging stage.

        The manifest is checked first, so a corrupted file is never
        registered. Registering the same bytes again returns the existing id.
        """
        path = Path(path)
        manifest = check_file(path)
        sha = manifest["sha256"]
        bundle_id = sha[:ID_LENGTH]
        index = self._read()
        if bundle_id in index["bundles"]:
            return bundle_id
        target = self.root / "bundles" / bundle_id / "model.joblib"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        shutil.copyfile(manifest_path(path), manifest_path(target))
        if file_sha256(target) != sha:
            shutil.rmtree(target.parent)
            raise BundleIntegrityError(f"{path.name}: copy differs from the source")
        now = self._now()
        index["bundles"][bundle_id] = {
            "sha256": sha,
            "stage": "staging",
            "registered_at": now,
            "source": str(path),
            "note": note,
            "metrics": metrics or {},
            "package_version": manifest.get("package_version"),
            "threshold": manifest.get("threshold"),
            "lineage": manifest.get("lineage") or {},
        }
        index["history"].append(
            {
                "time": now,
                "id": bundle_id,
                "from": None,
                "to": "staging",
                "reason": note or "registered",
            }
        )
        self._write(index)
        return bundle_id

    def transition(self, ref: str, stage: str, reason: str) -> str:
        """Move a bundle to ``stage``; promotion archives the current production."""
        if stage not in STAGES:
            raise RegistryError(f"unknown stage '{stage}'")
        if not reason.strip():
            raise RegistryError("a transition needs a reason")
        bundle_id = self.resolve_id(ref)
        index = self._read()
        entry = index["bundles"][bundle_id]
        current = entry["stage"]
        if stage not in TRANSITIONS[current]:
            raise RegistryError(f"cannot move a bundle from {current} to {stage}")
        now = self._now()
        if stage == "production":
            for other_id, other in index["bundles"].items():
                if other["stage"] == "production":
                    other["stage"] = "archived"
                    index["history"].append(
                        {
                            "time": now,
                            "id": other_id,
                            "from": "production",
                            "to": "archived",
                            "reason": f"replaced by {bundle_id}",
                        }
                    )
        entry["stage"] = stage
        index["history"].append(
            {
                "time": now,
                "id": bundle_id,
                "from": current,
                "to": stage,
                "reason": reason,
            }
        )
        self._write(index)
        return bundle_id

    def in_stage(self, stage: str) -> list[str]:
        bundles = self._read()["bundles"]
        return sorted(
            (b for b, e in bundles.items() if e["stage"] == stage),
            key=lambda b: bundles[b]["registered_at"],
        )

    def path(self, bundle_id: str) -> Path:
        return self.root / "bundles" / bundle_id / "model.joblib"

    def load(
        self, ref: str | None = None, stage: str = "production"
    ) -> tuple[str, ModelBundle]:
        """Load a bundle by id, or the latest bundle in ``stage``.

        The file must match the SHA-256 held in the index before the manifest
        checks and unpickling in :func:`load_bundle` run.
        """
        if ref is not None:
            bundle_id = self.resolve_id(ref)
        else:
            ids = self.in_stage(stage)
            if not ids:
                raise RegistryError(f"no bundle in {stage}")
            bundle_id = ids[-1]
        entry = self._read()["bundles"][bundle_id]
        path = self.path(bundle_id)
        if file_sha256(path) != entry["sha256"]:
            raise BundleIntegrityError(
                f"bundle {bundle_id}: file differs from the hash in the registry"
            )
        return bundle_id, load_bundle(path)

    def previous_production(self) -> str:
        """The bundle that was in production before the current one."""
        index = self._read()
        current = [b for b, e in index["bundles"].items() if e["stage"] == "production"]
        for event in reversed(index["history"]):
            if (
                event["from"] == "production"
                and event["to"] == "archived"
                and event["id"] not in current
                and index["bundles"][event["id"]]["stage"] == "archived"
            ):
                return event["id"]
        raise RegistryError("no archived bundle was in production before")

    def rollback(self, reason: str) -> str:
        """Return the previous production bundle to production.

        The bundle goes from archived to staging and is then promoted, so the
        transition rules and the history are the same as for a release.
        """
        if not reason.strip():
            raise RegistryError("a rollback needs a reason")
        bundle_id = self.previous_production()
        self.transition(bundle_id, "staging", f"rollback: {reason}")
        return self.transition(bundle_id, "production", f"rollback: {reason}")

    def resign(self, key: bytes | str | None = None) -> list[str]:
        """Sign every registered manifest with ``key`` or the environment key.

        Each file is checked against the index hash first, so a bundle that
        was replaced on disk is never signed with the new key.
        """
        index = self._read()
        signed = []
        for bundle_id, entry in sorted(index["bundles"].items()):
            path = self.path(bundle_id)
            if file_sha256(path) != entry["sha256"]:
                raise BundleIntegrityError(
                    f"bundle {bundle_id}: file differs from the hash in the registry"
                )
            kid = resign_bundle(path, key)
            index["history"].append(
                {
                    "time": self._now(),
                    "id": bundle_id,
                    "from": entry["stage"],
                    "to": entry["stage"],
                    "reason": f"manifest signed with key {kid}",
                }
            )
            signed.append(bundle_id)
        self._write(index)
        return signed

    def verify(self) -> pd.DataFrame:
        """Integrity of every registered bundle: index hash, manifest, signature.

        The signature is checked when a key is set in the environment. The
        bundles are not unpickled.
        """
        rows = []
        for bundle_id, entry in sorted(self._read()["bundles"].items()):
            path = self.path(bundle_id)
            try:
                if not path.exists():
                    raise BundleIntegrityError("file missing")
                if file_sha256(path) != entry["sha256"]:
                    raise BundleIntegrityError("file differs from the registry hash")
                manifest = check_file(path)
                # Older index entries have no lineage to compare.
                expected = entry.get("lineage")
                if expected is not None and manifest.get("lineage", {}) != expected:
                    raise BundleIntegrityError(
                        "manifest lineage differs from the index"
                    )
                status, detail = "ok", ""
            except (BundleIntegrityError, ValueError) as exc:
                status, detail = "failed", str(exc)
            rows.append(
                {
                    "id": bundle_id,
                    "stage": entry["stage"],
                    "status": status,
                    "detail": detail,
                }
            )
        return pd.DataFrame(rows, columns=["id", "stage", "status", "detail"])

    def table(self) -> pd.DataFrame:
        bundles = self._read()["bundles"]
        rows = [
            {
                "id": b,
                "stage": e["stage"],
                "registered_at": e["registered_at"],
                "threshold": e["threshold"],
                "data": str((e.get("lineage") or {}).get("data_sha256") or "")[:12],
                "revision": str((e.get("lineage") or {}).get("source_revision") or "")[
                    :12
                ],
                "note": e["note"],
            }
            for b, e in bundles.items()
        ]
        cols = ["id", "stage", "registered_at", "threshold", "data", "revision", "note"]
        return pd.DataFrame(rows, columns=cols).sort_values("registered_at")

    def history(self) -> pd.DataFrame:
        cols = ["time", "id", "from", "to", "reason"]
        return pd.DataFrame(self._read()["history"], columns=cols)


def bundle_from_environment() -> tuple[str | None, ModelBundle]:
    """Bundle for a service: the production bundle of ``CREDIT_RISK_REGISTRY``
    when it is set, otherwise the file ``CREDIT_RISK_MODEL``."""
    root = os.environ.get("CREDIT_RISK_REGISTRY")
    if root:
        return BundleRegistry(root).load(stage="production")
    path = os.environ.get("CREDIT_RISK_MODEL", "artifacts/model.joblib")
    return None, load_bundle(path)
