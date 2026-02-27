import importlib.util
import sys
from pathlib import Path

import pytest

from credit_risk.cli import build_parser
from credit_risk.cli_help import ARGUMENT_HELP

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("docs", ROOT / "scripts/docs.py")
assert _spec is not None and _spec.loader is not None
docs = importlib.util.module_from_spec(_spec)
sys.modules["docs"] = docs
_spec.loader.exec_module(docs)


def test_documentation_refers_only_to_things_that_exist():
    assert docs.check() == []


def test_command_reference_is_current():
    assert docs.REFERENCE.read_text() == docs.render_reference(build_parser())


def test_every_argument_is_described():
    parsers, helps = docs.subcommands(build_parser())
    assert all(helps.values())
    missing = [
        f"{name} {action.dest}"
        for name, parser in parsers.items()
        for action in parser._actions
        if not action.help
    ]
    assert missing == []


def test_shared_help_texts_name_existing_arguments():
    parsers, _ = docs.subcommands(build_parser())
    names = {
        name: {(a.option_strings or [a.dest])[0] for a in parser._actions}
        for name, parser in parsers.items()
    }
    anywhere = set().union(*names.values())
    for key in ARGUMENT_HELP:
        command, _, argument = key.rpartition(" ")
        assert argument in (names[command] if command else anywhere), key


def test_anchors_follow_the_rules_of_github():
    text = "# A, b (c)\n\n```\n# not a heading\n```\n\n## Cut-off\n\n## Cut-off\n"
    assert docs.anchors(text) == {"a-b-c", "cut-off", "cut-off-1"}


def test_broken_links_are_reported(tmp_path):
    (tmp_path / "other.md").write_text("# Title\n")
    page = tmp_path / "page.md"
    page.write_text(
        "# Page\n[a](other.md#title) [b](#page) [c](https://example.com/x)\n"
        "[d](gone.md) [e](other.md#gone) [f](#gone)\n"
    )
    assert list(docs.check_links(page)) == [
        "link to missing file: gone.md",
        "link to missing heading: other.md#gone",
        "link to missing heading: #gone",
    ]


def test_commands_are_read_from_shell_blocks():
    text = (
        "```bash\n# credit-risk skipped\nid=$(credit-risk registry register m.joblib)\n"
        "credit-risk power \\\n  --power 0.8   # note\n```\n"
        "```python\ncredit-risk ignored\n```\n"
    )
    assert [c.split() for c in docs.shell_commands(text)] == [
        ["credit-risk", "registry", "register", "m.joblib"],
        ["credit-risk", "power", "--power", "0.8", "#", "note"],
    ]


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        ("credit-risk power --power 0.8  # note", None),
        ("credit-risk nothing", "invalid choice"),
        ("credit-risk power --pwer 0.8", "unrecognized arguments"),
        ("credit-risk validate", "required"),
    ],
)
def test_command_lines_are_parsed(command, reason):
    problem = docs.check_command(command, build_parser())
    assert problem is None if reason is None else reason in problem


@pytest.mark.parametrize(
    ("span", "reason"),
    [
        ("credit-risk verify-bundle MODEL --data FILE", None),
        ("credit-risk monitor --registry", None),
        ("credit-risk monitor --registri", "unknown option"),
        ("credit-risk <command> --help", None),
        ("credit-risk nothing", "unknown command"),
        ("make test", None),
        ("make nothing", "unknown make target"),
        ("evaluation/emp.py", None),
        ("evaluation/gone.py", "missing file"),
        ("artifacts/metrics.json", None),
    ],
)
def test_inline_code_is_checked(span, reason):
    problem = docs.check_span(span, ROOT, build_parser())
    assert problem is None if reason is None else reason in problem
