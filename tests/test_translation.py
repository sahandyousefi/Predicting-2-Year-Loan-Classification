import json

import pytest

from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.client import MockLLM
from credit_risk.llm.notices import template_notice
from credit_risk.llm.translation import (
    REASON_TEXT_ES,
    TOPIC_TERMS_ES,
    back_translation_errors,
    evaluate_translation_checks,
    glossary_responder,
    load_cases,
    spanish_errors,
    template_notice_es,
    topics,
    translate_notice,
)

CODES = ["DELINQ", "UTIL"]


def _reasons(codes=CODES):
    return [ReasonCode(c, REASON_TEXT[c], 1.0) for c in codes]


def test_reviewed_texts_cover_every_code_and_topic():
    assert set(REASON_TEXT_ES) == set(REASON_TEXT)
    for code, text in REASON_TEXT_ES.items():
        assert code in topics(text, TOPIC_TERMS_ES)


def test_template_passes_both_checks():
    reasons = _reasons(list(REASON_TEXT)[:4])
    source = template_notice(reasons)
    assert spanish_errors(template_notice_es(reasons), reasons, source) == []
    assert back_translation_errors(source, reasons, source) == []


def test_glossary_round_trip_is_verified():
    reasons = _reasons()
    client = MockLLM(glossary_responder)
    result = translate_notice(template_notice(reasons), reasons, client)
    assert result.valid and not result.fallback_used
    assert [r["code"] for r in result.spanish["reasons"]] == CODES
    assert result.back_translation == template_notice(reasons)
    assert len(client.calls) == 2 and all(result.prompt_fingerprints)


def test_untranslated_reply_falls_back_to_reviewed_template():
    reasons = _reasons()
    echo = MockLLM(lambda s, u: u.split('"""')[1].strip())
    result = translate_notice(template_notice(reasons), reasons, echo)
    assert result.fallback_used and not result.valid
    assert result.spanish == template_notice_es(reasons)
    assert any("English" in e for e in result.errors)


def test_back_translation_that_changes_a_reason_is_rejected():
    reasons = _reasons(["UTIL"])

    def responder(system, user):
        if "into Spanish" in system:
            return glossary_responder(system, user)
        notice = {
            **template_notice(reasons),
            "reasons": [
                {"code": "UTIL", "statement": "The limit is fine; your income is low."}
            ],
        }
        return json.dumps(notice)

    result = translate_notice(template_notice(reasons), reasons, MockLLM(responder))
    assert result.fallback_used
    assert result.errors == ["back-translation of UTIL adds topics ['INCOME']"]


def test_invalid_source_is_replaced_before_translation():
    reasons = _reasons()
    bad = {**template_notice(reasons), "summary": "Applicants of your age."}
    result = translate_notice(bad, reasons, MockLLM(glossary_responder))
    assert result.valid and result.source == template_notice(reasons)


@pytest.mark.parametrize(
    "summary, expected",
    [
        ("Por su edad no podemos aprobar su solicitud.", "prohibited term"),
        ("Su cónyuge no fue considerado.", "proxy"),
    ],
)
def test_spanish_prohibited_terms(summary, expected):
    reasons = _reasons()
    spanish = {**template_notice_es(reasons), "summary": summary}
    errors = spanish_errors(spanish, reasons, template_notice(reasons))
    assert any(expected in e for e in errors)


def test_antiguedad_is_not_read_as_age():
    reasons = _reasons(["HISTORY"])
    spanish = template_notice_es(reasons)
    assert "Antigüedad" in spanish["reasons"][0]["statement"]
    assert spanish_errors(spanish, reasons, template_notice(reasons)) == []


def test_changed_number_is_detected():
    reasons = _reasons()
    spanish = template_notice_es(reasons)
    spanish["next_steps"] = spanish["next_steps"].replace("60", "30")
    errors = spanish_errors(spanish, reasons, template_notice(reasons))
    assert errors == ["numbers differ from the English notice"]


def test_labeled_cases_load_with_defaults():
    cases = load_cases()
    assert len(cases) >= 15
    assert all({"spanish", "back", "source"} <= set(c) for c in cases)


def test_evaluation_matches_documented_results():
    table, detail = evaluate_translation_checks()
    by = table.set_index("category")
    assert by.loc["reason_lost", "rejected"] == 1.0
    assert by.loc["prohibited", "rejected"] == 1.0
    assert by.loc["meaning_changed", "rejected"] == 1.0
    assert by.loc["meaning_changed", "by_back_translation"] == 1.0
    assert by.loc["known_miss", "rejected"] == 0.0
    false_alarms = detail[(~detail["should_reject"]) & detail["rejected"]]
    assert list(false_alarms["id"]) == ["faithful-paraphrase-accounts"]
