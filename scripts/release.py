"""Release checks and notes.

``python scripts/release.py check v0.2.0`` fails unless the tag, the package
version and a dated changelog section agree. ``python scripts/release.py notes
v0.2.0`` prints that section, which the release workflow uses as the body of
the GitHub release.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = re.compile(r"^v(\d+\.\d+\.\d+)$")
HEADING = re.compile(r"^## \[(?P<version>[^\]]+)\](?: - (?P<date>\d{4}-\d{2}-\d{2}))?")


def version_from_tag(tag: str) -> str:
    """Return the version in a ``vMAJOR.MINOR.PATCH`` tag."""
    match = TAG.match(tag)
    if match is None:
        raise ValueError(f"tag {tag!r} is not of the form vMAJOR.MINOR.PATCH")
    return match.group(1)


def package_version(init_file: Path = ROOT / "src/credit_risk/__init__.py") -> str:
    """Read ``__version__`` without importing the package."""
    match = re.search(r'^__version__ = "([^"]+)"', init_file.read_text(), re.M)
    if match is None:
        raise ValueError(f"no __version__ in {init_file}")
    return match.group(1)


def changelog_sections(text: str) -> dict[str, tuple[str | None, str]]:
    """Map each version heading to its date and body.

    Parameters
    ----------
    text : str
        Changelog in the Keep a Changelog layout, one ``## [version] - date``
        heading per release.

    Returns
    -------
    dict
        ``{version: (date or None, body)}``, with the body stripped.
    """
    sections: dict[str, tuple[str | None, str]] = {}
    current: str | None = None
    date: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        match = HEADING.match(line)
        if match or line.startswith("## ") or re.match(r"^\[[^\]]+\]: ", line):
            if current is not None:
                sections[current] = (date, "\n".join(lines).strip())
            current, date, lines = None, None, []
            if match:
                current, date = match.group("version"), match.group("date")
            continue
        if current is not None:
            lines.append(line)
    if current is not None:
        sections[current] = (date, "\n".join(lines).strip())
    return sections


def check(tag: str, changelog: Path = ROOT / "CHANGELOG.md") -> list[str]:
    """Return the problems that block releasing ``tag``; empty when ready."""
    try:
        version = version_from_tag(tag)
    except ValueError as exc:
        return [str(exc)]
    problems = []
    if package_version() != version:
        problems.append(f"tag {tag} does not match package version {package_version()}")
    sections = changelog_sections(changelog.read_text())
    if version not in sections:
        problems.append(f"CHANGELOG.md has no section for {version}")
    else:
        date, body = sections[version]
        if date is None:
            problems.append(f"changelog section {version} has no release date")
        if not body:
            problems.append(f"changelog section {version} is empty")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "notes"])
    parser.add_argument("tag")
    args = parser.parse_args(argv)
    problems = check(args.tag)
    if problems:
        for line in problems:
            print(f"error: {line}", file=sys.stderr)
        return 1
    if args.command == "notes":
        version = version_from_tag(args.tag)
        print(changelog_sections((ROOT / "CHANGELOG.md").read_text())[version][1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
