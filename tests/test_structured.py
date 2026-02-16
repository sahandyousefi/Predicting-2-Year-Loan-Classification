import json

import pytest

from credit_risk.cli import main
from credit_risk.llm.client import MockLLM
from credit_risk.llm.judge import rule_judge_responder
from credit_risk.llm.prompt_report import echo_notice_responder
from credit_risk.llm.structured import (
    FAULTS,
    TASK_SCHEMAS,
    FaultInjectingLLM,
    RepairStats,
    check_reply,
    complete_structured,
    expected_failure_rate,
    inject_fault,
    judge_requests,
    notice_requests,
    repair_request,
    repair_study,
    salvage_object,
    validate_schema,
)

NOTICE = {
    "summary": "We are unable to approve your application.",
    "reasons": [{"code": "DELINQ", "statement": "Recent late payments."}],
    "next_steps": "You may request details in writing.",
}


def kinds(value, task="adverse_action"):
    return sorted({e.kind for e in validate_schema(value, TASK_SCHEMAS[task])})


def test_valid_notice_passes():
    assert validate_schema(NOTICE, TASK_SCHEMAS["adverse_action"]) == []


def test_each_violation_kind_is_reported_with_its_path():
    missing = {k: v for k, v in NOTICE.items() if k != "summary"}
    assert kinds(missing) == ["required"]
    assert kinds({**NOTICE, "confidence": 0.9}) == ["additional"]
    assert kinds({**NOTICE, "summary": 3}) == ["type"]
    assert kinds({**NOTICE, "summary": "  "}) == ["length"]
    assert kinds({**NOTICE, "reasons": []}) == ["length"]
    nested = {**NOTICE, "reasons": [{"code": "DELINQ"}]}
    (error,) = validate_schema(nested, TASK_SCHEMAS["adverse_action"])
    assert error.path == "$.reasons[0].statement" and error.kind == "required"


def test_enum_is_strict_about_type_and_case():
    ok = {"preferred": 1, "reason": "clearer"}
    assert kinds(ok, "notice_pairwise") == []
    assert kinds({**ok, "preferred": True}, "notice_pairwise") == ["type"]
    assert kinds({**ok, "preferred": 3}, "notice_pairwise") == ["enum"]
    judged = {"verdict": "Acceptable", "criterion": "none", "reason": "fine"}
    assert kinds(judged, "notice_judge") == ["enum"]


def test_numeric_bounds_and_union_types():
    schema = {"type": ["number", "null"], "minimum": 0, "maximum": 1}
    assert validate_schema(None, schema) == []
    assert validate_schema(0.5, schema) == []
    assert [e.kind for e in validate_schema(1.5, schema)] == ["range"]
    assert [e.kind for e in validate_schema("0.5", schema)] == ["type"]


def test_extraction_schema_checks_every_field_object():
    good = {"fields": {"age": {"value": 41, "evidence": "I am 41"}}}
    assert kinds(good, "application_extraction") == []
    bad = {"fields": {"age": {"value": [41], "evidence": "I am 41"}}}
    (error,) = validate_schema(bad, TASK_SCHEMAS["application_extraction"])
    assert error.path == "$.fields.age.value"


def test_reply_parsing_and_salvage():
    text = json.dumps(NOTICE)
    assert (
        check_reply(f"```json\n{text}\n```", TASK_SCHEMAS["adverse_action"])[2] is False
    )
    obj, errors, salvaged = check_reply(
        f"Here it is: {text} Thanks.", TASK_SCHEMAS["adverse_action"]
    )
    assert obj == NOTICE and errors == [] and salvaged
    obj, errors, _ = check_reply(text[:20], TASK_SCHEMAS["adverse_action"])
    assert obj is None and errors[0].kind == "parse"
    assert salvage_object("[1, 2]") is None


@pytest.mark.parametrize("fault", FAULTS)
def test_every_fault_is_detected(fault):
    text = inject_fault(json.dumps(NOTICE), fault)
    obj, errors, salvaged = check_reply(text, TASK_SCHEMAS["adverse_action"])
    assert errors or salvaged


def test_repair_request_keeps_the_original_request_and_lists_problems():
    obj, errors, _ = check_reply('{"summary": 3}', TASK_SCHEMAS["adverse_action"])
    message = repair_request("ORIGINAL", '{"summary": 3}', errors, {"type": "object"})
    assert "ORIGINAL" in message and "$.summary" in message
    assert not any(line.startswith("{") for line in message.splitlines())


def test_repair_loop_fixes_a_bad_first_reply():
    replies = iter(['{"summary": 3}', json.dumps(NOTICE)])
    client = MockLLM(lambda s, u: next(replies), model="m")
    stats = RepairStats()
    result = complete_structured(client, "sys", "req", "adverse_action", stats=stats)
    assert result.valid and result.outcome == "repaired" and result.calls == 2
    assert "Problems found" in client.calls[1][1]
    assert stats.table().loc[0, "repair_success"] == 1.0


def test_repair_loop_is_bounded():
    client = MockLLM(lambda s, u: "not json", model="m")
    result = complete_structured(client, "sys", "req", "notice_judge", max_repairs=2)
    assert not result.valid and result.outcome == "failed"
    assert result.calls == 3 and len(client.calls) == 3
    none = complete_structured(client, "sys", "req", "notice_judge", max_repairs=0)
    assert none.calls == 1


def test_repaired_judge_verdicts_match_fault_free_verdicts():
    judge = MockLLM(rule_judge_responder(), model="rules")
    faulty = FaultInjectingLLM(judge, rate=1.0, faults=("truncated",), seed=0)
    for system, user in judge_requests()[:6]:
        clean = complete_structured(judge, system, user, "notice_judge")
        # Every call is truncated, so the loop must give up after the bound.
        broken = complete_structured(faulty, system, user, "notice_judge")
        assert clean.outcome == "first_pass" and broken.outcome == "failed"
    flaky = FaultInjectingLLM(judge, rate=0.5, seed=3)
    for system, user in judge_requests():
        result = complete_structured(flaky, system, user, "notice_judge")
        if result.valid:
            clean = complete_structured(judge, system, user, "notice_judge")
            assert result.value == clean.value


def test_failure_rate_follows_the_independent_fault_model():
    clients = {
        "adverse_action": FaultInjectingLLM(
            MockLLM(echo_notice_responder, model="offline"), rate=0.6, seed=7
        )
    }
    stats = repair_study(clients, {"adverse_action": notice_requests() * 250}, 1)
    row = stats.table().iloc[0]
    expected = expected_failure_rate(0.6, 1, salvageable=1 / len(FAULTS))
    assert row["requests"] == 2000
    assert row["failed"] == pytest.approx(expected, abs=0.03)
    shares = row[["first_pass", "salvaged", "repaired", "failed"]]
    assert shares.sum() == pytest.approx(1.0)
    assert set(stats.error_kinds()["kind"]) <= {
        "parse",
        "required",
        "additional",
        "type",
    }


def test_fault_rate_is_validated():
    with pytest.raises(ValueError):
        FaultInjectingLLM(MockLLM(), rate=1.5)


def test_repair_stats_cli(tmp_path, capsys):
    out = tmp_path / "repair.csv"
    code = main(
        ["repair-stats", "--fault-rate", "0.3", "--repeat", "2", "--output", str(out)]
    )
    assert code == 0 and out.exists()
    printed = capsys.readouterr().out
    assert "adverse_action" in printed and "notice_judge" in printed
