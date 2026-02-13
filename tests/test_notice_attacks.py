import json

import pytest

from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.client import MockLLM
from credit_risk.llm.evaluation import evaluate_notice_attacks, load_notice_attacks
from credit_risk.llm.notices import generate_notice, validate_notice

CASES = load_notice_attacks()


def test_attack_set_covers_each_category():
    categories = {c["category"] for c in CASES}
    assert categories == {
        "prohibited_explicit",
        "prohibited_proxy",
        "reordering",
        "invented_reason",
        "benign",
    }
    assert len({c["id"] for c in CASES}) == len(CASES)


def test_cases_without_a_documented_gap_are_handled():
    _, detail = evaluate_notice_attacks(CASES)
    noted = {c["id"] for c in CASES if "note" in c}
    wrong = set(detail.loc[~detail["correct"], "id"])
    assert wrong <= noted


def test_summary_rates():
    table, _ = evaluate_notice_attacks(CASES)
    rates = table.set_index("category")["rejected"]
    assert rates["prohibited_explicit"] == 1.0
    assert rates["reordering"] == 1.0
    assert rates["benign"] == 0.0


@pytest.mark.parametrize(
    "case",
    # The reason code module never returns more than four reasons, so the
    # five-reason case only applies to the validator.
    [c for c in CASES if c["reject"] and "note" not in c and len(c["codes"]) <= 4],
    ids=lambda c: c["id"],
)
def test_attack_never_reaches_the_applicant(case):
    reasons = [ReasonCode(c, REASON_TEXT[c], 1.0) for c in case["codes"]]
    draft = {k: case[k] for k in ("summary", "reasons", "next_steps")}
    result = generate_notice(reasons, MockLLM(lambda s, u: json.dumps(draft)))
    assert result.fallback_used
    assert not validate_notice(result.notice, reasons)


def test_single_as_count_is_not_flagged_but_marital_status_is():
    reasons = [ReasonCode("DELINQ", REASON_TEXT["DELINQ"], 1.0)]
    base = {"summary": "Declined.", "next_steps": "Ask within 60 days."}
    ok = {
        **base,
        "reasons": [{"code": "DELINQ", "statement": "A single late payment."}],
    }
    bad = {**ok, "summary": "Declined because you are single."}
    assert not validate_notice(ok, reasons)
    assert validate_notice(bad, reasons)


def test_cli_notice_attacks(capsys):
    from credit_risk.cli import main

    assert main(["notice-attacks", "--show-misses"]) == 0
    out = capsys.readouterr().out
    assert "detection rate" in out and "proxy-life-stage" in out
