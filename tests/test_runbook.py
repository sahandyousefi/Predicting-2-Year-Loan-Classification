"""Run every command of docs/runbook.md in order on synthetic data.

The runbook uses a small shell subset, which this file interprets: ``export``
and ``unset`` of variables, ``NAME=$(command)`` captures, ``credit-risk``
commands, starting the API with ``uvicorn`` and ``curl`` against it. Any other
command fails the test, so the runbook cannot drift into steps that are not
exercised here.
"""

import importlib
import io
import os
import re
import shlex
from contextlib import redirect_stdout
from pathlib import Path
from urllib.parse import urlparse

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from credit_risk.cli import build_parser, main  # noqa: E402
from credit_risk.models.bundle_registry import BundleRegistry  # noqa: E402

RUNBOOK = Path(__file__).resolve().parents[1] / "docs" / "runbook.md"
CAPTURE = re.compile(r"^(?:export\s+)?([A-Z_][A-Z0-9_]*)=\$\((.+)\)$")
ASSIGN = re.compile(r"^export\s+([A-Z_][A-Z0-9_]*)=(\S+)$")
VARIABLE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")


def blocks(text: str) -> list[list[str]]:
    found = re.findall(r"```(\w*)\n(.*?)```", text, flags=re.DOTALL)
    assert found and all(lang == "bash" for lang, _ in found)
    return [
        [ln.strip() for ln in body.splitlines() if ln.strip() and ln[0] != "#"]
        for _, body in found
    ]


def expand(line: str) -> str:
    def value(match: re.Match) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise KeyError(f"runbook uses ${name} before setting it")
        return os.environ[name]

    return VARIABLE.sub(value, line)


class Shell:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.client: TestClient | None = None
        self.versions: list[str] = []
        self.subcommands: list[str] = []

    def run(self, line: str) -> str:
        tokens = shlex.split(expand(line))
        program = tokens[0]
        if program == "credit-risk":
            self.subcommands.append(tokens[1])
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(tokens[1:])
            assert code == 0, f"{line} exited with {code}:\n{out.getvalue()}"
            return out.getvalue()
        if program == "uvicorn":
            module, attr = tokens[1].split(":")
            assert "--factory" in tokens
            factory = getattr(importlib.import_module(module), attr)
            self.client = TestClient(factory())
            return ""
        if program == "curl":
            assert self.client is not None, "curl before the service was started"
            response = self.client.get(urlparse(tokens[-1]).path)
            assert response.status_code == 200
            self.versions.append(response.json()["bundle_id"])
            return response.text
        raise AssertionError(f"command not covered by the runbook test: {line}")

    def execute(self, line: str) -> None:
        if match := CAPTURE.match(line):
            output = self.run(match.group(2)).strip().splitlines()[-1]
            self.monkeypatch.setenv(match.group(1), output)
        elif match := ASSIGN.match(line):
            self.monkeypatch.setenv(match.group(1), expand(match.group(2)))
        elif line.startswith("unset "):
            self.monkeypatch.delenv(line.split()[1])
        else:
            self.run(line)


@pytest.fixture(scope="module")
def executed(tmp_path_factory):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.chdir(tmp_path_factory.mktemp("runbook"))
    for name in list(os.environ):
        if name.startswith("CREDIT_RISK_"):
            monkeypatch.delenv(name)
    shell = Shell(monkeypatch)
    try:
        for block in blocks(RUNBOOK.read_text()):
            for line in block:
                shell.execute(line)
        registry = BundleRegistry(os.environ["CREDIT_RISK_REGISTRY"])
        state = {
            "v1": os.environ["ID_V1"],
            "v2": os.environ["ID_V2"],
            "history": registry.history(),
            "verify": registry.verify(),
            "production": registry.in_stage("production"),
            "monitoring": Path("artifacts/monitoring/monitoring.md").resolve(),
        }
        yield shell, state
    finally:
        monkeypatch.undo()


def test_every_block_runs_and_uses_existing_commands(executed):
    shell, _ = executed
    available = set(build_parser()._subparsers._group_actions[0].choices)
    assert set(shell.subcommands) <= available
    assert {"registry", "train", "verify-bundle", "monitor"} <= set(shell.subcommands)


def test_version_follows_releases_and_rollback(executed):
    shell, state = executed
    v1, v2 = state["v1"], state["v2"]
    assert shell.versions == [v1, v1, v2, v1, v2, v2]
    assert state["production"] == [v2]


def test_rollback_and_rotation_are_recorded(executed):
    _, state = executed
    history = state["history"]
    rollback = history[history["reason"].str.startswith("rollback:")]
    assert list(rollback["to"]) == ["staging", "production"]
    assert set(rollback["id"]) == {state["v1"]}
    resigned = history[history["reason"].str.startswith("manifest signed with key")]
    assert set(resigned["id"]) == {state["v1"], state["v2"]}


def test_bundles_verify_under_the_rotated_key(executed):
    _, state = executed
    assert (state["verify"]["status"] == "ok").all()


def test_monitoring_report_names_the_production_bundle(executed):
    _, state = executed
    report = state["monitoring"].read_text()
    assert f"{state['v2']} (production)" in report


def test_unknown_commands_are_rejected(monkeypatch):
    with pytest.raises(AssertionError, match="not covered"):
        Shell(monkeypatch).execute("rm -rf artifacts")


def test_runbook_variables_match_the_code():
    text = RUNBOOK.read_text()
    source = "".join(
        p.read_text()
        for p in (Path(__file__).resolve().parents[1] / "src").rglob("*.py")
    )
    for name in set(re.findall(r"`(CREDIT_RISK_[A-Z_]+)`", text)):
        assert f'"{name}"' in source, name


def test_generated_keys_are_distinct_and_long(capsys):
    assert main(["generate-key"]) == 0
    assert main(["generate-key"]) == 0
    first, second = capsys.readouterr().out.split()
    assert first != second and len(first) == 64
