import json
from datetime import datetime, timedelta, timezone

import pytest

from credit_risk.cli import main
from credit_risk.models.bundle_registry import BundleRegistry, RegistryError
from credit_risk.models.persistence import BundleIntegrityError, save_bundle
from credit_risk.serving.app_logic import demo_bundle


class Clock:
    def __init__(self):
        self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self):
        self.t += timedelta(minutes=1)
        return self.t


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    root = tmp_path_factory.mktemp("bundles")
    return [
        save_bundle(demo_bundle(n=1200, seed=s), root / f"model_{s}.joblib")
        for s in (0, 1)
    ]


@pytest.fixture
def registry(tmp_path):
    return BundleRegistry(tmp_path / "registry", clock=Clock())


def test_register_is_keyed_by_content(registry, bundles):
    first = registry.register(bundles[0], note="baseline")
    assert len(first) == 16
    assert registry.register(bundles[0]) == first
    second = registry.register(bundles[1])
    assert second != first
    assert registry.in_stage("staging") == [first, second]
    assert registry.resolve_id(first[:8]) == first


def test_promotion_archives_previous_production(registry, bundles):
    a, b = (registry.register(p) for p in bundles)
    registry.transition(a, "production", "initial release")
    registry.transition(b, "production", "better calibration")
    assert registry.in_stage("production") == [b]
    assert registry.in_stage("archived") == [a]
    history = registry.history()
    assert list(history["to"]) == [
        "staging",
        "staging",
        "production",
        "archived",
        "production",
    ]
    assert history.iloc[3]["reason"] == f"replaced by {b}"


def test_transition_rules(registry, bundles):
    a = registry.register(bundles[0])
    with pytest.raises(RegistryError):
        registry.transition(a, "production", "  ")
    with pytest.raises(RegistryError):
        registry.transition(a, "retired", "x")
    registry.transition(a, "archived", "superseded")
    with pytest.raises(RegistryError):
        registry.transition(a, "production", "skip staging")
    registry.transition(a, "staging", "restored for comparison")
    with pytest.raises(RegistryError):
        registry.resolve_id("abc")


def test_load_by_stage_and_id(registry, bundles):
    with pytest.raises(RegistryError):
        registry.load(stage="production")
    a = registry.register(bundles[0])
    registry.transition(a, "production", "release")
    bundle_id, bundle = registry.load()
    assert bundle_id == a and 0 < bundle.threshold < 1
    assert registry.load(a[:10])[0] == a


def test_load_detects_replaced_file_and_manifest(registry, bundles, tmp_path):
    a = registry.register(bundles[0])
    registry.transition(a, "production", "release")
    # Replace the registered file and rewrite its manifest consistently, which
    # passes the manifest check but not the hash held by the index.
    target = registry.path(a)
    other = save_bundle(demo_bundle(n=1200, seed=5), tmp_path / "x.joblib")
    target.write_bytes(other.read_bytes())
    target.with_name(target.name + ".manifest.json").write_text(
        other.with_name(other.name + ".manifest.json").read_text()
    )
    with pytest.raises(BundleIntegrityError, match="hash in the registry"):
        registry.load()


def test_corrupted_bundle_is_not_registered(registry, bundles, tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(bundles[0].read_bytes() + b"x")
    manifest = bundles[0].with_name(bundles[0].name + ".manifest.json")
    bad.with_name(bad.name + ".manifest.json").write_text(manifest.read_text())
    with pytest.raises(BundleIntegrityError):
        registry.register(bad)
    assert registry.table().empty


def test_index_is_valid_json_after_each_write(registry, bundles):
    a = registry.register(bundles[0])
    registry.transition(a, "production", "release")
    index = json.loads(registry.index_path.read_text())
    assert index["bundles"][a]["stage"] == "production"
    assert not registry.index_path.with_suffix(".json.tmp").exists()


def test_api_serves_production_bundle(registry, bundles, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from credit_risk.serving.api import create_app

    a = registry.register(bundles[0])
    registry.transition(a, "production", "release")
    monkeypatch.setenv("CREDIT_RISK_REGISTRY", str(registry.root))
    client = TestClient(create_app())
    assert client.get("/version").json()["bundle_id"] == a


def test_cli_registry_commands(bundles, tmp_path, capsys):
    root = str(tmp_path / "reg")
    assert main(["registry", "register", str(bundles[0]), "--root", root]) == 0
    bundle_id = capsys.readouterr().out.strip()
    args = ["registry", "promote", bundle_id[:8], "--root", root, "--reason", "ok"]
    assert main(args) == 0
    assert main(["registry", "list", "--root", root]) == 0
    assert "production" in capsys.readouterr().out
    assert main(["registry", "promote", "zz", "--root", root, "--reason", "x"]) == 2


def test_monitoring_job_reads_from_registry(bundles, tmp_path):
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic

    root = tmp_path / "reg"
    registry = BundleRegistry(root)
    bundle_id = registry.register(bundles[0])
    registry.transition(bundle_id, "production", "release")
    paths = []
    for seed in (2, 3):
        path = tmp_path / f"sample_{seed}.csv"
        make_synthetic(SyntheticSpec(n=800, seed=seed)).to_csv(path, index=False)
        paths.append(str(path))
    out = tmp_path / "monitoring"
    args = ["monitor", *paths, "--registry", str(root), "--fail-on", "none"]
    assert main([*args, "--output-dir", str(out)]) == 0
    assert f"bundle: {bundle_id} (production)" in (out / "monitoring.md").read_text()


def test_rollback_restores_previous_production(registry, bundles):
    a, b = (registry.register(p) for p in bundles)
    registry.transition(a, "production", "release")
    with pytest.raises(RegistryError, match="no archived bundle"):
        registry.rollback("alert")
    registry.transition(b, "production", "refit")
    with pytest.raises(RegistryError):
        registry.rollback(" ")
    assert registry.rollback("red alert") == a
    assert registry.in_stage("production") == [a]
    assert registry.rollback("cause cleared") == b


def test_resign_and_verify_after_key_rotation(registry, bundles, monkeypatch):
    old, new = "o" * 32, "n" * 32
    monkeypatch.setenv("CREDIT_RISK_SIGNING_KEY", old)
    a = registry.register(save_bundle_copy(bundles[0], registry.root.parent, old))
    assert (registry.verify()["status"] == "ok").all()
    monkeypatch.setenv("CREDIT_RISK_SIGNING_KEY", new)
    assert "signed with key" in registry.verify()["detail"].iloc[0]
    assert registry.resign() == [a]
    assert (registry.verify()["status"] == "ok").all()
    registry.path(a).write_bytes(registry.path(a).read_bytes() + b"x")
    assert registry.verify()["status"].iloc[0] == "failed"
    with pytest.raises(BundleIntegrityError, match="hash in the registry"):
        registry.resign()


def save_bundle_copy(path, root, key):
    from credit_risk.models.persistence import resign_bundle

    target = root / "signed" / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(path.read_bytes())
    target.with_name(target.name + ".manifest.json").write_text(
        path.with_name(path.name + ".manifest.json").read_text()
    )
    resign_bundle(target, key)
    return target
