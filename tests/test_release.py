import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("release", ROOT / "scripts/release.py")
assert _spec is not None and _spec.loader is not None
release = importlib.util.module_from_spec(_spec)
sys.modules["release"] = release
_spec.loader.exec_module(release)

CHANGELOG = """# Changelog

## [Unreleased]

- pending change

## [0.2.0] - 2026-03-01

### Added

- feature two

## [0.1.0]

## [0.0.1] - 2026-01-01

- first

[0.2.0]: https://example.org/v0.2.0
"""


def test_version_from_tag():
    assert release.version_from_tag("v1.2.3") == "1.2.3"
    for bad in ("1.2.3", "v1.2", "v1.2.3rc1"):
        with pytest.raises(ValueError):
            release.version_from_tag(bad)


def test_changelog_sections_split_on_headings_and_link_references():
    sections = release.changelog_sections(CHANGELOG)
    assert set(sections) == {"Unreleased", "0.2.0", "0.1.0", "0.0.1"}
    assert sections["0.2.0"] == ("2026-03-01", "### Added\n\n- feature two")
    assert sections["0.1.0"] == (None, "")
    assert sections["0.0.1"] == ("2026-01-01", "- first")
    assert sections["Unreleased"][0] is None


def test_check_reports_each_problem(tmp_path, monkeypatch):
    path = tmp_path / "CHANGELOG.md"
    path.write_text(CHANGELOG)
    monkeypatch.setattr(release, "package_version", lambda: "0.2.0")
    assert release.check("v0.2.0", path) == []
    problems = release.check("v0.1.0", path)
    assert any("does not match package version" in p for p in problems)
    assert any("no release date" in p for p in problems)
    assert any("is empty" in p for p in problems)
    assert release.check("v9.9.9", path)[-1] == "CHANGELOG.md has no section for 9.9.9"
    assert "not of the form" in release.check("latest", path)[0]


def test_repository_is_ready_to_tag_its_current_version():
    from credit_risk import __version__

    assert release.package_version() == __version__
    assert release.check(f"v{__version__}") == []


def test_package_metadata_takes_the_version_from_the_package():
    text = (ROOT / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in text
    assert 'attr = "credit_risk.__version__"' in text
