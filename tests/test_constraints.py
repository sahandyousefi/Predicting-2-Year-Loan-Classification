import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "constraints", ROOT / "scripts/constraints.py"
)
assert _spec is not None and _spec.loader is not None
constraints = importlib.util.module_from_spec(_spec)
sys.modules["constraints"] = constraints
_spec.loader.exec_module(constraints)

WORKFLOWS = ROOT / ".github" / "workflows"


def test_every_tested_dependency_is_pinned_within_its_range():
    for version, path in constraints.constraint_files().items():
        pins = constraints.read_pins(path.read_text())
        requirements = constraints.declared_requirements(version)
        assert constraints.check(pins, requirements) == []


def test_markers_select_the_requirement_of_the_python_version():
    def xgboost(version):
        found = constraints.declared_requirements(version, extras=["gbm"])
        return [str(r.specifier) for r in found if r.name == "xgboost"]

    assert xgboost("3.10") == ["<3.1,>=2.0"]
    assert xgboost("3.12") == [">=2.0"]


def test_constraints_cover_the_ci_matrix():
    job = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]["test"]
    matrix = job["strategy"]["matrix"]["python-version"]
    assert set(matrix) == set(constraints.constraint_files())


def test_makefile_resolves_the_extras_that_are_checked():
    makefile = (ROOT / "Makefile").read_text()
    extras = re.search(r"^TESTED_EXTRAS = (.+)$", makefile, re.M).group(1)
    assert tuple(extras.split()) == constraints.EXTRAS


def test_weekly_job_installs_without_pins():
    text = (WORKFLOWS / "dependencies.yml").read_text()
    install = next(
        step["run"]
        for step in yaml.safe_load(text)["jobs"]["newest"]["steps"]
        if step.get("name") == "Install newest releases"
    )
    assert "constraints" not in install
    assert "--upgrade-strategy eager" in install


def test_check_reports_missing_and_out_of_range_pins():
    pins = constraints.read_pins("numpy==1.20.0  # old\n\nPyYAML==6.0.3\n")
    requirements = [Requirement(r) for r in ("numpy>=1.24", "pyyaml>=6.0", "scipy")]
    assert constraints.check(pins, requirements) == [
        "numpy==1.20.0 violates numpy>=1.24",
        "scipy has no pin",
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [("numpy>=1.24", "not an exact pin"), ("a-b==1\na_b==2", "pinned twice")],
)
def test_read_pins_rejects_ranges_and_duplicates(text, message):
    with pytest.raises(ValueError, match=message):
        constraints.read_pins(text)


def test_compare_lists_only_changed_packages():
    pins = {"a": Version("1.0"), "b": Version("2.0"), "c": Version("3.0")}
    installed = {"a": Version("1.0.0"), "b": Version("2.1"), "d": Version("1")}
    assert constraints.compare(pins, installed) == [
        ("b", Version("2.0"), Version("2.1"))
    ]
