import json

import pytest

from credit_risk.data.synthetic_applications import make_applications
from credit_risk.data.synthetic_pii import add_personal_data
from credit_risk.llm.client import MockLLM
from credit_risk.llm.extraction import extract_fields
from credit_risk.llm.extraction_baseline import rule_based_responder
from credit_risk.llm.pii import Span, detect, evaluate_redaction, redact


@pytest.mark.parametrize(
    ("text", "value", "kind"),
    [
        ("My name is Jordan Lee.", "Jordan Lee", "NAME"),
        ("Regards, Maria Gonzalez-Silva", "Maria Gonzalez-Silva", "NAME"),
        ("Please ask Mr. Novak.", "Novak", "NAME"),
        ("Write to jlee+loans@example.com today.", "jlee+loans@example.com", "EMAIL"),
        ("Call (312) 555-0142 after six.", "(312) 555-0142", "PHONE"),
        ("Call 312-555-0142.", "312-555-0142", "PHONE"),
        ("My SSN is 123-45-6789.", "123-45-6789", "SSN"),
        ("Card 4111 1111 1111 1111 expires soon.", "4111 1111 1111 1111", "ACCOUNT"),
        ("Checking 0012345678 at my bank.", "0012345678", "ACCOUNT"),
        ("Account number: 77-1203", "77-1203", "ACCOUNT"),
        (
            "I live at 42 Birch Street, Springfield, IL 62704.",
            "42 Birch Street, Springfield, IL 62704",
            "ADDRESS",
        ),
    ],
)
def test_detects_each_entity_type(text, value, kind):
    spans = detect(text)
    assert [(text[s.start : s.end], s.kind) for s in spans] == [(value, kind)]


@pytest.mark.parametrize(
    "text",
    [
        "I earn $4,200 a month and pay $1,150 toward my loans.",
        "I earn 10000 dollars per month after tax.",
        "I'm 45 and I am using 62% of my limits.",
        "My take-home pay is about 5.5k a month.",
        "I am asking to borrow $12,500. I was 30-59 days late twice.",
        "I have 3 open credit accounts and two dependents.",
    ],
)
def test_figures_needed_for_extraction_are_kept(text):
    assert redact(text).text == text


def test_redact_replaces_spans_with_placeholders():
    text = "My name is Wei Chen, phone 312-555-0142."
    result = redact(text)
    assert result.text == "My name is [NAME], phone [PHONE]."
    assert result.counts["NAME"] == 1 and result.counts["EMAIL"] == 0


def test_overlaps_keep_the_longer_span():
    # A card number also matches the digit-run rule piecewise; one span is kept.
    spans = detect("card 4111-1111-1111-1111")
    assert len(spans) == 1 and spans[0].kind == "ACCOUNT"


def test_clean_synthetic_applications_are_unchanged():
    sample = make_applications(200, seed=3)
    assert all(redact(t).text == t for t in sample.texts)


def test_generator_spans_point_at_the_entities():
    apps = make_applications(50, seed=1)
    sample = add_personal_data(apps.texts, rate=1.0, hard_rate=0.0, seed=1)
    for text, spans in zip(sample.texts, sample.spans):
        assert len(spans) == 6
        for span in spans:
            value = text[span.start : span.end]
            assert value and value == value.strip() and "." not in value[-1:]


def test_rule_forms_are_fully_recalled_and_other_forms_missed():
    apps = make_applications(150, seed=2)
    sample = add_personal_data(apps.texts, rate=0.6, hard_rate=0.3, seed=2)
    table = evaluate_redaction(sample.texts, sample.spans, sample.hard)
    row = table.set_index("kind").loc["all"]
    assert row["recall, rule forms"] == 1.0
    assert row["recall, other forms"] == 0.0
    assert 0 < row["leak rate"] < 1
    assert 0.8 < row["precision"] <= 1.0


def test_evaluation_counts_false_positives():
    texts = ["My name is Jordan Lee. My employer is Harbor Freight Logistics."]
    gold = [[Span(11, 21, "NAME")]]
    table = evaluate_redaction(texts, gold).set_index("kind")
    assert table.loc["NAME", "recall"] == 1.0
    assert table.loc["NAME", "precision"] == 0.5


def test_extraction_prompt_never_contains_personal_data():
    apps = make_applications(40, seed=4)
    sample = add_personal_data(apps.texts, rate=1.0, hard_rate=0.0, seed=4)
    client = MockLLM(rule_based_responder)
    for text, spans in zip(sample.texts, sample.spans):
        result = extract_fields(text, client)
        prompt = client.calls[-1][1]
        assert all(text[s.start : s.end] not in prompt for s in spans)
        assert sum(result.redactions.values()) >= len(spans)


def test_redaction_does_not_change_extracted_values():
    apps = make_applications(60, seed=5)
    sample = add_personal_data(apps.texts, rate=0.7, seed=5)
    client = MockLLM(rule_based_responder)
    for raw, text in zip(apps.texts, sample.texts):
        clean = extract_fields(raw, client, redact_pii=False).values
        redacted = extract_fields(text, client).values
        assert json.dumps(clean, sort_keys=True) == json.dumps(redacted, sort_keys=True)
