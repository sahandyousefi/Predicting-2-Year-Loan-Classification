import json
from dataclasses import replace

import joblib
import pytest

from credit_risk.cli import main
from credit_risk.data.schema import schema_fingerprint
from credit_risk.models.persistence import (
    BundleIntegrityError,
    check_bundle,
    file_sha256,
    load_bundle,
    manifest_path,
    save_bundle,
)
from credit_risk.serving.app_logic import demo_bundle


@pytest.fixture(scope="module")
def bundle():
    return demo_bundle(n=1500)


@pytest.fixture()
def saved(bundle, tmp_path):
    return save_bundle(bundle, tmp_path / "model.joblib")


def test_round_trip_writes_a_matching_manifest(saved, bundle):
    manifest = json.loads(manifest_path(saved).read_text())
    assert manifest["sha256"] == file_sha256(saved)
    assert manifest["schema_fingerprint"] == schema_fingerprint()
    assert manifest["features"] == bundle.features
    loaded = load_bundle(saved)
    assert loaded.features == bundle.features
    assert loaded.threshold == pytest.approx(bundle.threshold)


def test_modified_file_is_rejected_before_unpickling(saved, monkeypatch):
    with open(saved, "ab") as fh:
        fh.write(b"\0")
    calls = []
    monkeypatch.setattr(joblib, "load", lambda *a, **k: calls.append(a))
    with pytest.raises(BundleIntegrityError, match="size"):
        load_bundle(saved)
    manifest = json.loads(manifest_path(saved).read_text())
    manifest["size_bytes"] = saved.stat().st_size
    manifest_path(saved).write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match="SHA-256"):
        load_bundle(saved)
    assert calls == []


def test_missing_manifest_requires_explicit_trust(saved):
    manifest_path(saved).unlink()
    with pytest.raises(BundleIntegrityError, match="no manifest"):
        load_bundle(saved)
    assert load_bundle(saved, verify=False).features


def test_version_policy(bundle, tmp_path):
    patch = save_bundle(replace(bundle, package_version="0.1.9"), tmp_path / "a.joblib")
    assert load_bundle(patch).package_version == "0.1.9"
    minor = save_bundle(replace(bundle, package_version="0.2.0"), tmp_path / "b.joblib")
    with pytest.raises(BundleIntegrityError, match="package 0.2.0"):
        load_bundle(minor)
    assert load_bundle(minor, allow_version_mismatch=True)


def test_schema_and_input_checks(bundle):
    assert check_bundle(bundle) == []
    assert "input schema" in check_bundle(replace(bundle, schema_fingerprint="x"))[0]
    extra = replace(bundle, features=[*bundle.features, "zip_code"])
    problems = check_bundle(extra)
    assert any("zip_code" in p for p in problems)
    assert any("background" in p for p in problems)
    assert "threshold" in check_bundle(replace(bundle, threshold=1.5))[0]


def test_manifest_must_agree_with_bundle(saved):
    manifest = json.loads(manifest_path(saved).read_text())
    manifest["features"] = manifest["features"][:3]
    manifest_path(saved).write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match="manifest features"):
        load_bundle(saved)


def test_verify_bundle_cli(saved, capsys):
    assert main(["verify-bundle", str(saved)]) == 0
    assert "ok: sha256" in capsys.readouterr().out
    with open(saved, "ab") as fh:
        fh.write(b"\0")
    assert main(["verify-bundle", str(saved)]) == 1
    assert "failed" in capsys.readouterr().out
