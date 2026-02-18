import json

import pytest

from credit_risk.cli import main
from credit_risk.models.bundle_registry import BundleRegistry
from credit_risk.models.persistence import (
    KEY_ENV,
    REQUIRE_ENV,
    BundleIntegrityError,
    file_sha256,
    key_id,
    load_bundle,
    manifest_path,
    resign_bundle,
    save_bundle,
    sign_manifest,
    signing_key,
    verify_signature,
)
from credit_risk.serving.app_logic import demo_bundle

KEY = "k" * 40
OTHER = "z" * 40


@pytest.fixture(scope="module")
def bundle():
    return demo_bundle(n=1200, seed=0)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    monkeypatch.delenv(REQUIRE_ENV, raising=False)


def _manifest(path):
    return json.loads(manifest_path(path).read_text())


def test_signature_round_trip():
    manifest = {"file": "m.joblib", "sha256": "ab" * 32, "threshold": 0.3}
    signed = sign_manifest(manifest, KEY.encode())
    assert verify_signature(signed, KEY.encode()) == []
    assert signed["signature"]["key_id"] == key_id(KEY.encode())
    tampered = {**signed, "threshold": 0.9}
    assert verify_signature(tampered, KEY.encode()) == [
        "manifest signature does not match its content"
    ]
    assert "signed with key" in verify_signature(signed, OTHER.encode())[0]
    assert verify_signature(manifest, KEY.encode()) == ["manifest is not signed"]


def test_short_keys_are_refused():
    with pytest.raises(ValueError):
        signing_key("short")
    assert signing_key() is None


def test_save_signs_with_key_from_environment(bundle, tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, KEY)
    path = save_bundle(bundle, tmp_path / "m.joblib")
    assert _manifest(path)["signature"]["algorithm"] == "HMAC-SHA256"
    assert load_bundle(path).threshold == bundle.threshold


def test_unsigned_bundle_is_refused_when_a_key_is_set(bundle, tmp_path, monkeypatch):
    path = save_bundle(bundle, tmp_path / "m.joblib")
    assert "signature" not in _manifest(path)
    load_bundle(path)
    monkeypatch.setenv(KEY_ENV, KEY)
    with pytest.raises(BundleIntegrityError, match="not signed"):
        load_bundle(path)


def test_replacing_bundle_and_manifest_needs_the_key(bundle, tmp_path):
    path = save_bundle(bundle, tmp_path / "m.joblib", key=KEY)
    # An attacker without the key replaces the file and recomputes the hash.
    other = save_bundle(demo_bundle(n=1200, seed=3), tmp_path / "o.joblib")
    path.write_bytes(other.read_bytes())
    forged = _manifest(path)
    forged.update(sha256=file_sha256(path), size_bytes=path.stat().st_size)
    manifest_path(path).write_text(json.dumps(forged))
    with pytest.raises(BundleIntegrityError, match="does not match its content"):
        load_bundle(path, key=KEY)
    # Re-signing with a guessed key gives a different key id.
    manifest_path(path).write_text(json.dumps(sign_manifest(forged, OTHER.encode())))
    with pytest.raises(BundleIntegrityError, match="signed with key"):
        load_bundle(path, key=KEY)


def test_required_signature_without_key(bundle, tmp_path, monkeypatch):
    path = save_bundle(bundle, tmp_path / "m.joblib", key=KEY)
    monkeypatch.setenv(REQUIRE_ENV, "1")
    with pytest.raises(BundleIntegrityError, match="no key is set"):
        load_bundle(path)
    monkeypatch.setenv(KEY_ENV, KEY)
    load_bundle(path)


def test_resign_for_key_rotation(bundle, tmp_path):
    path = save_bundle(bundle, tmp_path / "m.joblib", key=KEY)
    assert resign_bundle(path, key=OTHER) == key_id(OTHER.encode())
    load_bundle(path, key=OTHER)
    with pytest.raises(BundleIntegrityError):
        load_bundle(path, key=KEY)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(BundleIntegrityError):
        resign_bundle(path, key=OTHER)


def test_registry_keeps_and_checks_signatures(bundle, tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, KEY)
    path = save_bundle(bundle, tmp_path / "m.joblib")
    registry = BundleRegistry(tmp_path / "reg")
    bundle_id = registry.register(path)
    registry.transition(bundle_id, "production", "release")
    assert registry.load()[0] == bundle_id
    monkeypatch.setenv(KEY_ENV, OTHER)
    with pytest.raises(BundleIntegrityError, match="signed with key"):
        registry.load()


def test_sign_and_verify_cli(bundle, tmp_path, monkeypatch, capsys):
    path = save_bundle(bundle, tmp_path / "m.joblib")
    assert main(["sign-bundle", str(path)]) == 1
    monkeypatch.setenv(KEY_ENV, KEY)
    assert main(["sign-bundle", str(path)]) == 0
    assert main(["verify-bundle", str(path)]) == 0
    out = capsys.readouterr().out
    assert f"signature: valid, key {key_id(KEY.encode())}" in out
    monkeypatch.delenv(KEY_ENV)
    assert main(["verify-bundle", str(path)]) == 0
    assert "not verified: no key" in capsys.readouterr().out
