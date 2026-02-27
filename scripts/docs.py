"""Command reference and consistency checks for the documentation.

``python scripts/docs.py write`` generates ``docs/cli_reference.md`` from the
argument parser. ``python scripts/docs.py check`` fails when that file is out
of date, or when the Markdown files refer to something that does not exist: a
relative link or heading anchor, a ``credit-risk`` command or option, a
``make`` target or a file of the repository.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import shlex
import sys
from collections.abc import Iterator
from pathlib import Path

from credit_risk.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "cli_reference.md"
HEADER = """# Command Reference

Every `credit-risk` command with its arguments and defaults. This file is generated from the argument parser by `python scripts/docs.py write`; examples by topic are in [commands.md](commands.md).
"""  # noqa: E501

FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.M | re.S)
SPAN = re.compile(r"`([^`\n]+)`")
LINK = re.compile(r"\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#{1,6} (.+)$", re.M)
PATH = re.compile(r"^[\w.-]+(?:/[\w.-]+)+\.(?:py|md|ya?ml|json|ipynb|toml|txt)$")
# Written by runs or supplied by the user, so absent from the repository.
OUTPUT_DIRS = ("artifacts/", "reports/")


def subcommands(
    parser: argparse.ArgumentParser,
) -> tuple[dict[str, argparse.ArgumentParser], dict[str, str]]:
    """Return the parser and the help line of every subcommand."""
    action = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    helps = {a.dest: a.help or "" for a in action._choices_actions}
    return dict(action.choices), helps


def _default(action: argparse.Action) -> str:
    if action.required:
        return "required"
    if action.nargs == 0:
        return "flag"
    if action.default is None:
        return ""
    if isinstance(action.default, (list, tuple)):
        return f"`{' '.join(str(v) for v in action.default)}`"
    return f"`{action.default}`" if action.default != "" else ""


def render_reference(parser: argparse.ArgumentParser) -> str:
    """Render the command reference as Markdown.

    The text is built from the parser's actions and not from its help output,
    whose layout changes between Python versions.
    """
    parsers, helps = subcommands(parser)
    lines = [HEADER]
    for name in sorted(parsers):
        summary = helps[name]
        lines.append(f"## {name}\n\n{summary[:1].upper()}{summary[1:]}.\n")
        rows = []
        for action in parsers[name]._actions:
            if isinstance(action, argparse._HelpAction):
                continue
            label = ", ".join(action.option_strings) or action.dest
            notes = [action.help] if action.help else []
            if action.choices is not None:
                options = ", ".join(f"`{c}`" for c in action.choices)
                notes.append(f"one of {options}")
            note = "; ".join(notes).replace("|", "\\|")
            rows.append(f"| `{label}` | {_default(action)} | {note} |")
        if rows:
            head = "| Argument | Default | Description |\n| --- | --- | --- |"
            lines.append("\n".join([head, *rows]) + "\n")
    return "\n".join(lines)


def documents(root: Path = ROOT) -> list[Path]:
    """Return the Markdown files that are checked.

    The changelog and the roadmap are checked for links only, since their
    entries may name files and commands of earlier states.
    """
    return sorted(
        [root / "README.md", root / "data" / "README.md", *(root / "docs").glob("*.md")]
    )


def anchors(text: str) -> set[str]:
    """Return the heading anchors GitHub generates for a Markdown text."""
    seen: dict[str, int] = {}
    found = set()
    for heading in HEADING.findall(FENCE.sub("", text)):
        slug = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        found.add(f"{slug}-{count}" if count else slug)
    return found


def check_links(path: Path) -> Iterator[str]:
    """Yield the relative links of a file whose target or anchor is missing."""
    for link in LINK.findall(FENCE.sub("", path.read_text())):
        if re.match(r"[a-z]+:", link):
            continue
        target, _, anchor = link.partition("#")
        file = (path.parent / target).resolve() if target else path
        if not file.exists():
            yield f"link to missing file: {link}"
        elif anchor and anchor not in anchors(file.read_text()):
            yield f"link to missing heading: {link}"


def shell_commands(text: str) -> Iterator[str]:
    """Yield the ``credit-risk`` command lines of the shell blocks of a text."""
    for language, body in FENCE.findall(text):
        if language != "bash":
            continue
        for line in body.replace("\\\n", " ").splitlines():
            match = re.search(r"(?:^|\$\(|\s)(credit-risk\s[^)]*)", line)
            if match and not line.lstrip().startswith("#"):
                yield match.group(1).split(" > ")[0].strip()


def check_command(command: str, parser: argparse.ArgumentParser) -> str | None:
    """Return why a complete command line does not parse, or ``None``."""
    error = io.StringIO()
    try:
        with contextlib.redirect_stderr(error):
            parser.parse_args(shlex.split(command, comments=True)[1:])
    except SystemExit:
        reason = error.getvalue().strip().splitlines()[-1]
        return f"command does not parse: {command} ({reason})"
    return None


def check_span(span: str, root: Path, parser: argparse.ArgumentParser) -> str | None:
    """Return the problem of an inline code span, or ``None``.

    Inline commands are often partial, so only the command name and the names
    of the options are checked.
    """
    words = span.split()
    if words[0] == "credit-risk" and len(words) > 1:
        parsers = subcommands(parser)[0]
        if words[1].startswith("<"):
            return None
        if words[1] not in parsers:
            return f"unknown command: {span}"
        known = parsers[words[1]]._option_string_actions
        for word in words[2:]:
            if word.startswith("--") and word.split("=")[0] not in known:
                return f"unknown option {word}: {span}"
    elif words[0] == "make" and len(words) > 1:
        makefile = (root / "Makefile").read_text()
        for word in words[1:]:
            if not re.search(rf"^{re.escape(word)}:", makefile, re.M):
                return f"unknown make target: {span}"
    elif PATH.match(span) and not span.startswith(OUTPUT_DIRS):
        bases = (root, root / "src", root / "src" / "credit_risk")
        if not any((base / span).exists() for base in bases):
            return f"missing file: {span}"
    return None


def check(root: Path = ROOT) -> list[str]:
    """Return every problem found in the documentation."""
    parser = build_parser()
    problems = []
    for path in documents(root):
        text = path.read_text()
        found = list(check_links(path))
        found += [p for c in shell_commands(text) if (p := check_command(c, parser))]
        for span in SPAN.findall(FENCE.sub("", text)):
            if span.strip() and (problem := check_span(span, root, parser)):
                found.append(problem)
        problems += [f"{path.relative_to(root)}: {problem}" for problem in found]
    for name in ("CHANGELOG.md", "ROADMAP.md"):
        problems += [f"{name}: {problem}" for problem in check_links(root / name)]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["write", "check"])
    args = parser.parse_args(argv)
    reference = render_reference(build_parser())
    if args.command == "write":
        REFERENCE.write_text(reference)
        print(f"wrote {REFERENCE.relative_to(ROOT)}")
        return 0
    problems = check()
    if not REFERENCE.exists() or REFERENCE.read_text() != reference:
        problems.append("docs/cli_reference.md is out of date; run scripts/docs.py")
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
