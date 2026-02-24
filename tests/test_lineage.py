import json
from dataclasses import replace

import pandas as pd
import pytest

from credit_risk.cli import main
from credit_risk.config import load_config
from credit_risk.data.io import load_dataset
from credit_risk.models.bundle_registry import BundleRegistry
from credit_risk.models.lineage import (
    REVISION_ENV,
    build_lineage,
    config_sha256,
    describe,
    frame_sha256,
    source_revision,
    verify_lineage,
)
from credit_risk.models.persistence import (
    BundleIntegrityError,
    load_bundle,
    manifest_path,
    save_bundle,
)
from credit_risk.serving.app_logic import demo_bundle


@pytest.fixture()
def frame():
    return pd.DataFrame({"a": [1, 2, 3], "b": [0.5, 0.25, 0.125]})


def test_frame_hash_detects_any_change(frame):
    base = frame_sha256(frame)
    assert base == frame_sha256(frame.copy())
    assert len(base) == 64
    changed = frame.copy()
    changed.loc[1, "b"] = 0.26
    assert frame_sha256(changed) != base
    assert frame_sha256(frame.iloc[::-1]) != base
    assert frame_sha256(frame.rename(columns={"a": "c"})) != base
    assert frame_sha256(frame.astype({"a": float})) != base
    assert frame_sha256(frame.set_axis([10, 11, 12])) == base


def test_config_hash_is_canonical():
    cfg = load_config()
    assert config_sha256(cfg) == config_sha256(load_config())
    assert config_sha256({"x": 1, "y": 2}) == config_sha256({"y": 2, "x": 1})
    other = replace(cfg, model=replace(cfg.model, C=cfg.model.C * 2))
    assert config_sha256(other) != config_sha256(cfg)


def test_source_revision(monkeypatch, tmp_path):
    monkeypatch.setenv(REVISION_ENV, "abc123")
    assert source_revision() == ("abc123", None)
    monkeypatch.delenv(REVISION_ENV)
    assert source_revision(tmp_path) == (None, None)


def test_verify_and_describe(frame, monkeypatch):
    monkeypatch.setenv(REVISION_ENV, "0123456789abcdef")
    cfg = load_config()
    lineage = build_lineage(frame, cfg)
    assert lineage["data_rows"] == 3 and lineage["data_columns"] == 2
    assert verify_lineage(lineage, frame, cfg) == []
    assert verify_lineage(lineage) == []
    problems = verify_lineage(lineage, frame.iloc[:2])
    assert len(problems) == 2 and "2 rows" in problems[0]
    other = replace(cfg, output_dir="elsewhere")
    assert verify_lineage(lineage, config=other) == [
        "configuration hash differs from the training configuration"
    ]
    assert verify_lineage({}) == ["bundle has no lineage record"]
    line = describe(lineage)
    assert "(3 rows)" in line and "source 0123456789ab" in line
    assert describe({**lineage, "source_dirty": True}).endswith("uncommitted changes")
    assert describe(None) == "lineage: none"


@pytest.fixture()
def saved(tmp_path, frame):
    bundle = demo_bundle(n=1200)
    bundle.lineage = build_lineage(frame, load_config())
    return save_bundle(bundle, tmp_path / "model.joblib")


def test_manifest_carries_lineage(saved, frame):
    manifest = json.loads(manifest_path(saved).read_text())
    assert manifest["lineage"]["data_sha256"] == frame_sha256(frame)
    assert load_bundle(saved).lineage == manifest["lineage"]


def test_edited_manifest_lineage_is_rejected(saved, tmp_path):
    registry = BundleRegistry(tmp_path / "registry")
    bundle_id = registry.register(saved)
    entry = json.loads(registry.index_path.read_text())["bundles"][bundle_id]
    assert registry.table()["data"].iloc[0] == entry["lineage"]["data_sha256"][:12]
    for path in (saved, registry.path(bundle_id)):
        manifest = json.loads(manifest_path(path).read_text())
        manifest["lineage"]["data_sha256"] = "0" * 64
        manifest_path(path).write_text(json.dumps(manifest))
    with pytest.raises(BundleIntegrityError, match="lineage"):
        load_bundle(saved)
    table = registry.verify()
    assert table["status"].iloc[0] == "failed"
    assert "lineage" in table["detail"].iloc[0]


def test_trained_bundle_lineage_and_cli(tmp_path, capsys):
    first, second = tmp_path / "d1.csv", tmp_path / "d2.csv"
    assert main(["synthesize", str(first), "--n", "600", "--seed", "0"]) == 0
    assert main(["synthesize", str(second), "--n", "600", "--seed", "1"]) == 0
    out = tmp_path / "artifacts"
    assert main(["train", "--data", str(first), "--output-dir", str(out)]) == 0
    model = str(out / "model.joblib")
    lineage = load_bundle(model).lineage
    assert lineage["data_sha256"] == frame_sha256(load_dataset(first))
    assert lineage["config_sha256"] == config_sha256(load_config())
    capsys.readouterr()
    assert main(["verify-bundle", model, "--data", str(first)]) == 0
    assert "matches the given data" in capsys.readouterr().out
    assert main(["verify-bundle", model, "--data", str(second)]) == 1
    assert "data hash differs" in capsys.readouterr().out
