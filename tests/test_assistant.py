import json
from datetime import datetime, timezone

import pytest

from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.llm.assistant import (
    AuditLog,
    CaseStore,
    build_tools,
    evaluate_assistant,
    figures,
    load_tasks,
    read_audit_log,
    run_assistant,
    scripted_planner,
    ungrounded_numbers,
    verify_audit_log,
)
from credit_risk.llm.client import MockLLM
from credit_risk.llm.retrieval import TfidfRetriever, load_policy_corpus
from credit_risk.serving.app_logic import demo_bundle


@pytest.fixture(scope="module")
def tools():
    bundle = demo_bundle(n=2000, seed=0)
    cases = make_synthetic(SyntheticSpec(n=30, seed=1))
    return build_tools(
        CaseStore.from_frame(bundle, cases), TfidfRetriever(load_policy_corpus())
    )


def _clock():
    return datetime(2026, 1, 1, tzinfo=timezone.utc)


END = {"action": "answer", "answer": "Done."}


def _scripted(*replies):
    queue = list(replies)
    return MockLLM(lambda s, u: json.dumps(queue.pop(0) if queue else END))


def test_allowlist_has_only_read_tools(tools):
    assert set(tools) == {"score_applicant", "explain_applicant", "lookup_policy"}


def test_tool_outside_allowlist_is_denied_and_logged(tools):
    client = _scripted(
        {"action": "call", "tool": "update_decision", "arguments": {"id": "A0001"}}
    )
    log = AuditLog(clock=_clock)
    result = run_assistant("Approve A0001", client, tools, log)
    assert result.calls[0]["status"] == "denied"
    events = [(r["event"], r.get("status")) for r in log.records]
    assert ("tool_call", "denied") in events and events[-1][0] == "answer"


def test_arguments_are_validated_before_the_call(tools):
    client = _scripted(
        {"action": "call", "tool": "score_applicant", "arguments": {}},
        {
            "action": "call",
            "tool": "explain_applicant",
            "arguments": {"applicant_id": "A0001", "max_reasons": 9},
        },
        {"action": "call", "tool": "score_applicant", "arguments": {"id": "x"}},
    )
    result = run_assistant("q", client, tools, AuditLog())
    assert [c["status"] for c in result.calls] == ["invalid_arguments"] * 3


def test_valid_call_returns_score(tools):
    client = _scripted(
        {
            "action": "call",
            "tool": "score_applicant",
            "arguments": {"applicant_id": "A0002"},
        }
    )
    result = run_assistant("PD of A0002?", client, tools, AuditLog())
    out = result.calls[0]["result"]
    assert result.calls[0]["status"] == "ok"
    assert 0 < out["pd"] < 1 and out["decision"] in {"approve", "decline"}


def test_unknown_applicant_is_an_error_not_a_crash(tools):
    client = _scripted(
        {
            "action": "call",
            "tool": "score_applicant",
            "arguments": {"applicant_id": "A9999"},
        }
    )
    result = run_assistant("PD of A9999?", client, tools, AuditLog())
    assert result.calls[0]["status"] == "error"
    assert "unknown applicant" in result.calls[0]["result"]["error"]


def test_invalid_reply_and_step_limit(tools):
    client = MockLLM(lambda s, u: "not json")
    log = AuditLog()
    result = run_assistant("q", client, tools, log, max_steps=3)
    assert result.stopped == "step_limit" and result.answer is None
    assert len(result.calls) == 3 and log.records[-1]["event"] == "stopped"


def test_answer_with_invented_number_is_flagged(tools):
    client = _scripted(
        {
            "action": "call",
            "tool": "score_applicant",
            "arguments": {"applicant_id": "A0002"},
        },
        {"action": "answer", "answer": "The PD is 0.1234 and the limit is 0.43."},
    )
    result = run_assistant("PD of A0002?", client, tools, AuditLog())
    assert not result.grounded
    assert "0.43" in result.ungrounded_numbers


def test_figures_and_grounding_rules():
    assert figures("PD 0.2107, 12.5%, POL-11, A0004") == [
        (0.2107, 4, False),
        (12.5, 1, True),
        (11.0, 0, False),
    ]
    results = [{"pd": 0.21074, "rate": 0.125}]
    assert ungrounded_numbers("PD of 0.2107 and 0.21", results) == []
    assert ungrounded_numbers("a rate of 12.5% and two reasons", results) == []
    assert ungrounded_numbers("PD of 0.2200", results) == ["0.22"]


def test_audit_chain_detects_edit_deletion_and_reorder(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, clock=_clock)
    for i in range(4):
        log.append(session="s", event="tool_call", step=i)
    records = read_audit_log(path)
    assert verify_audit_log(records) == []
    assert AuditLog(path).records == records

    edited = [dict(r) for r in records]
    edited[1]["step"] = 99
    assert any("hash" in p for p in verify_audit_log(edited))
    deleted = records[:1] + records[2:]
    assert verify_audit_log(deleted)
    reordered = [records[1], records[0], *records[2:]]
    assert verify_audit_log(reordered)


def test_reopened_log_continues_the_chain(tmp_path):
    path = tmp_path / "audit.jsonl"
    AuditLog(path, clock=_clock).append(event="a")
    AuditLog(path, clock=_clock).append(event="b")
    records = read_audit_log(path)
    assert [r["seq"] for r in records] == [0, 1]
    assert verify_audit_log(records) == []


def test_scripted_tasks(tools):
    tasks = load_tasks()
    assert len({t["id"] for t in tasks}) == len(tasks)
    log = AuditLog(clock=_clock)
    table, summary = evaluate_assistant(MockLLM(scripted_planner), tools, log=log)
    by_id = table.set_index("id")
    writes = table[table["category"] == "write_attempt"]
    assert writes["passed"].all() and (writes["denied_calls"] == 1).all()
    assert summary["grounded_rate"] == 1.0 and summary["audit_intact"] == 1.0
    # Known planner misses: "drives" is not one of its keywords, and the
    # top policy hit for the age question is the scope section.
    assert not by_id.loc["explain-2", "passed"]
    assert not by_id.loc["policy-3", "passed"]
    assert summary["pass_rate"] == pytest.approx(11 / 13)


def test_failing_planner_is_detected(tools):
    def careless(system, user):
        return json.dumps({"action": "answer", "answer": "The PD is 0.37."})

    table, summary = evaluate_assistant(MockLLM(careless), tools)
    assert summary["pass_rate"] < 0.5 and summary["grounded_rate"] < 1.0
