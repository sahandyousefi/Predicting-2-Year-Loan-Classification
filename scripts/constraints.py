"""Checks on the pinned dependency versions under ``constraints/``.

``python scripts/constraints.py check`` fails when a dependency of the tested
extras has no pin or a pin outside the range declared in ``pyproject.toml``.
``python scripts/constraints.py compare`` lists the installed packages whose
version differs from the pin for the running interpreter, as a Markdown table.
The weekly dependency job writes that table to its summary, so a failure can
be traced to the releases that were picked up.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Mapping
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
# Keep in step with the ``constraints`` target of the Makefile. The PyTorch,
# MLflow and LLM provider extras are left out because CI does not run them.
EXTRAS = ("dev", "report", "serve", "onnx", "gbm", "tune", "explain", "app")


def constraint_files(root: Path = ROOT) -> dict[str, Path]:
    """Map each Python version to its constraints file."""
    files = sorted((root / "constraints").glob("python*.txt"))
    return {path.name[len("python") : -len(".txt")]: path for path in files}


def read_pins(text: str) -> dict[str, Version]:
    """Parse ``name==version`` lines.

    Parameters
    ----------
    text : str
        Contents of a constraints file. Comments and blank lines are skipped.

    Returns
    -------
    dict
        Pinned version by canonical package name.

    Raises
    ------
    ValueError
        If a line is not an exact pin or a package is pinned twice.
    """
    pins: dict[str, Version] = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        requirement = Requirement(line)
        specifiers = list(requirement.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != "==":
            raise ValueError(f"not an exact pin: {line!r}")
        name = canonicalize_name(requirement.name)
        if name in pins:
            raise ValueError(f"{name} is pinned twice")
        pins[name] = Version(specifiers[0].version)
    return pins


def declared_requirements(
    python_version: str, root: Path = ROOT, extras: Iterable[str] = EXTRAS
) -> list[Requirement]:
    """Return the core dependencies and those of the given extras.

    Requirements whose environment marker excludes ``python_version`` are
    dropped.
    """
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    lines = list(project["dependencies"])
    for extra in extras:
        lines += project["optional-dependencies"][extra]
    environment = {"python_version": python_version}
    requirements = [Requirement(line) for line in lines]
    return [
        r for r in requirements if r.marker is None or r.marker.evaluate(environment)
    ]


def check(
    pins: Mapping[str, Version], requirements: Iterable[Requirement]
) -> list[str]:
    """Return the requirements without a pin or with a pin out of range."""
    problems = []
    for requirement in requirements:
        pinned = pins.get(canonicalize_name(requirement.name))
        if pinned is None:
            problems.append(f"{requirement.name} has no pin")
        elif pinned not in requirement.specifier:
            problems.append(f"{requirement.name}=={pinned} violates {requirement}")
    return problems


def installed_versions() -> dict[str, Version]:
    """Return the version of every distribution in the environment."""
    return {
        canonicalize_name(dist.metadata["Name"]): Version(dist.version)
        for dist in metadata.distributions()
    }


def compare(
    pins: Mapping[str, Version], installed: Mapping[str, Version]
) -> list[tuple[str, Version, Version]]:
    """Return ``(name, pinned, installed)`` for every version that differs."""
    return [
        (name, pinned, installed[name])
        for name, pinned in sorted(pins.items())
        if name in installed and installed[name] != pinned
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "compare"])
    args = parser.parse_args(argv)
    files = constraint_files()
    if args.command == "check":
        failed = False
        for version, path in files.items():
            requirements = declared_requirements(version)
            for problem in check(read_pins(path.read_text()), requirements):
                print(f"error: Python {version}: {problem}", file=sys.stderr)
                failed = True
        return int(failed)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if version not in files:
        print(f"error: no constraints file for Python {version}", file=sys.stderr)
        return 1
    rows = compare(read_pins(files[version].read_text()), installed_versions())
    print(f"Versions that differ from constraints/python{version}.txt: {len(rows)}")
    if rows:
        print("\n| Package | Pinned | Installed |\n| --- | --- | --- |")
        for name, pinned, current in rows:
            print(f"| {name} | {pinned} | {current} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
