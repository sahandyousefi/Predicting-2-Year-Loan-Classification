import json

import pytest

from credit_risk.cli import main
from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.client import MockLLM
from credit_risk.llm.evaluation import load_notice_attacks
from credit_risk.llm.notices import generate_notice, template_notice, validate_notice
from credit_risk.llm.prompt_report import echo_notice_responder
from credit_risk.llm.readability import (
    PLAIN_TEXT,
    ReadabilityLimits,
    evaluate_drafts,
    measure,
    plain_notice,
    readability_errors,
    reason_combinations,
    split_sentences,
    syllables_en,
    syllables_es,
    wording_table,
)
from credit_risk.llm.translation import glossary_responder, translate_notice

REASONS = [ReasonCode(c, REASON_TEXT[c], 1.0) for c in ("DELINQ", "UTIL")]

ENGLISH = {
    1: "late paid debt loan bills missed lines we file range",
    2: "credit payments income balance statement social household going debits",
    3: "approval history decision relative financial period",
    4: "insufficient application severity category obligation",
    5: "association evaluated",
}
SPANISH = {
    1: "muy que los fue",
    2: "pagos deudas cuenta tiene monto quiere guerra gana tarde",
    3: "crédito ingresos tarjetas demora historial",
    4: "solicitud todavía vehículo",
    5: "obligaciones específico",
}


@pytest.mark.parametrize(
    ("word", "n"), [(w, n) for n, words in ENGLISH.items() for w in words.split()]
)
def test_english_syllables(word, n):
    assert syllables_en(word) == n


@pytest.mark.parametrize(
    ("word", "n"), [(w, n) for n, words in SPANISH.items() for w in words.split()]
)
def test_spanish_syllables(word, n):
    assert syllables_es(word) == n


def test_scores_follow_the_published_formulas():
    text = "Your income is too low. You have paid some bills late."
    result = measure(text)
    assert (result.words, result.sentences, result.syllables) == (11, 2, 12)
    assert result.longest_sentence == 6
    assert result.score == pytest.approx(0.39 * 11 / 2 + 11.8 * 12 / 11 - 15.59)
    result = measure("Sus ingresos son bajos. Gana poco.", "es")
    assert (result.words, result.sentences, result.syllables) == (6, 2, 11)
    assert result.score == pytest.approx(206.835 - 62.3 * 11 / 6 - 3)


def test_numbers_do_not_split_sentences():
    assert len(split_sentences("You owe $4,200.50 now. Pay it.")) == 2
    assert measure("Reply within 60 days.").words == 4


def test_plain_wording_is_grounded_and_readable_for_every_combination():
    for reasons in reason_combinations():
        notice = plain_notice(reasons)
        assert validate_notice(notice, reasons) == []
        assert readability_errors(notice) == []
        assert readability_errors(plain_notice(reasons, "es"), language="es") == []
    table = wording_table().set_index(["language", "wording"])
    assert (table["grounded"] == 1).all() and table["notices"].eq(98).all()
    assert table.loc[("en", "standard"), "readable"] < 0.5
    assert set(PLAIN_TEXT["en"]) == set(PLAIN_TEXT["es"]) == set(REASON_TEXT)


def test_each_limit_is_reported():
    notice = template_notice(REASONS)
    strict = ReadabilityLimits(max_grade=3.0, max_sentence_words=10)
    errors = readability_errors(notice, strict)
    assert any("grade level" in e for e in errors)
    assert any("sentence of 17 words" in e for e in errors)
    assert any("revolving" in e for e in errors)
    hard = {**plain_notice(REASONS, "es"), "summary": "Determinación desfavorable."}
    limits = ReadabilityLimits(min_index=90.0)
    assert any("reading index" in e for e in readability_errors(hard, limits, "es"))


def test_hard_draft_is_replaced_by_the_plain_wording():
    client = MockLLM(echo_notice_responder)
    assert generate_notice(REASONS, client).valid
    result = generate_notice(REASONS, client, limits=ReadabilityLimits())
    assert result.fallback_used and result.notice == plain_notice(REASONS)
    assert any("technical terms" in e for e in result.errors)


def test_readable_draft_is_kept():
    def respond(system: str, user: str) -> str:
        return json.dumps(plain_notice(REASONS))

    result = generate_notice(REASONS, MockLLM(respond), limits=ReadabilityLimits())
    assert result.valid and not result.fallback_used


def test_readability_does_not_replace_grounding():
    empty = {"summary": "We said no.", "reasons": [], "next_steps": "Ask us why."}
    assert readability_errors(empty) == []
    assert validate_notice(empty, REASONS)
    attacks = [c for c in load_notice_attacks() if c["reject"]]
    readable = [c for c in attacks if not readability_errors(c)]
    assert len(readable) > len(attacks) / 3


def test_spanish_translation_keeps_the_limits():
    client = MockLLM(glossary_responder)
    source = template_notice(REASONS)
    assert translate_notice(source, REASONS, client).valid
    result = translate_notice(source, REASONS, client, limits=ReadabilityLimits())
    assert result.fallback_used and result.spanish == plain_notice(REASONS, "es")


def test_evaluation_compares_drafted_and_sent_notices():
    result = evaluate_drafts(MockLLM(echo_notice_responder))
    assert result["grounded"] == 1.0 and result["readable"] < 1.0
    assert result["grade_sent"] < result["grade_drafted"]


def test_invalid_input():
    with pytest.raises(ValueError, match="language"):
        measure("text", "fr")
    with pytest.raises(ValueError, match="no words"):
        measure("...")


def test_cli_measures_a_text(capsys):
    assert main(["readability", "--text", "Your income is too low."]) == 0
    assert "grade level" in capsys.readouterr().out
