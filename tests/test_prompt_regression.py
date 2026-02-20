import json
import shutil

import pytest

from credit_risk.cli import main
from credit_risk.llm.prompt_regression import (
    LOCK_FILE,
    SNAPSHOT_DIR,
    check_lock,
    diff_snapshots,
    read_lock,
    read_templates,
    regression_inputs,
    snapshot,
    update_lock,
    write_snapshots,
)
from credit_risk.llm.prompts import PROMPT_DIR


@pytest.fixture
def prompt_dir(tmp_path):
    target = tmp_path / "prompts"
    shutil.copytree(PROMPT_DIR, target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


def _edit(path, old, new):
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def test_repository_prompts_match_lock_and_snapshots():
    assert check_lock(read_templates(), read_lock()) == []
    table, diffs = diff_snapshots()
    assert (table["status"] == "unchanged").all(), diffs


def test_every_prompt_has_regression_inputs():
    inputs = regression_inputs()
    for t in read_templates():
        assert t.variables <= set(inputs[t.name]), t.name


def test_snapshot_is_deterministic_and_uses_offline_responders():
    t = next(t for t in read_templates() if t.name == "adverse_action")
    a, b = snapshot(t), snapshot(t)
    assert a == b
    assert a["responder"] == "echo_notice"
    notice = json.loads(a["output"])
    assert [r["code"] for r in notice["reasons"]] == ["DELINQ", "UTIL"]


def test_edited_template_requires_version_bump(prompt_dir):
    _edit(prompt_dir / "policy_qa_v1.yaml", "Question", "Staff question")
    findings = check_lock(read_templates(prompt_dir), read_lock(prompt_dir))
    assert [(f.name, f.kind) for f in findings] == [("policy_qa", "changed")]
    assert "version 2" in findings[0].detail
    with pytest.raises(ValueError, match="changed"):
        update_lock(prompt_dir)


def test_new_version_is_locked_explicitly(prompt_dir):
    source = prompt_dir / "policy_qa_v1.yaml"
    new = prompt_dir / "policy_qa_v2.yaml"
    new.write_text(source.read_text().replace("version: 1", "version: 2"))
    findings = check_lock(read_templates(prompt_dir), read_lock(prompt_dir))
    assert {f.kind for f in findings} == {"unlocked", "duplicate"}
    with pytest.raises(ValueError, match="duplicate"):
        update_lock(prompt_dir)

    _edit(new, "Question", "Staff question")
    assert update_lock(prompt_dir) == ["policy_qa v2"]
    lock = json.loads((prompt_dir / LOCK_FILE).read_text())
    assert set(lock["policy_qa"]) == {"1", "2"}
    assert check_lock(read_templates(prompt_dir), read_lock(prompt_dir)) == []


def test_removed_version_is_reported(prompt_dir):
    (prompt_dir / "claim_judge_v1.yaml").unlink()
    findings = check_lock(read_templates(prompt_dir), read_lock(prompt_dir))
    assert [(f.name, f.kind) for f in findings] == [("claim_judge", "missing")]


def test_snapshot_diff_shows_changed_lines(prompt_dir):
    path = prompt_dir / SNAPSHOT_DIR / "notice_judge_v1.json"
    stored = json.loads(path.read_text())
    stored["user"] = stored["user"].replace("DELINQ, UTIL", "DELINQ")
    stored["output"] = "{}"
    path.write_text(json.dumps(stored))
    (prompt_dir / SNAPSHOT_DIR / "retired_v1.json").write_text("{}")
    table, diffs = diff_snapshots(prompt_dir)
    status = table.set_index("prompt")["status"]
    assert status["notice_judge_v1"] == "changed"
    assert status["retired_v1"] == "orphaned"
    assert table.set_index("prompt").loc["notice_judge_v1", "changed"] == "user, output"
    assert (
        "-" in diffs["notice_judge_v1"] and "DELINQ, UTIL" in diffs["notice_judge_v1"]
    )

    write_snapshots(prompt_dir)
    (prompt_dir / SNAPSHOT_DIR / "retired_v1.json").unlink()
    table, _ = diff_snapshots(prompt_dir)
    assert (table["status"] == "unchanged").all()


def test_missing_snapshot_is_new(prompt_dir):
    (prompt_dir / SNAPSHOT_DIR / "json_repair_v1.json").unlink()
    table, _ = diff_snapshots(prompt_dir)
    assert table.set_index("prompt").loc["json_repair_v1", "status"] == "new"


def test_cli_prompt_regression(capsys):
    assert main(["prompt-regression"]) == 0
    assert "adverse_action_v1 | unchanged" in capsys.readouterr().out
