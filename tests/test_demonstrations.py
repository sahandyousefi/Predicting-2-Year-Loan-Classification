import json

import pytest

from credit_risk.data.synthetic_applications import make_applications
from credit_risk.llm.client import MockLLM
from credit_risk.llm.demonstrations import (
    Demonstration,
    DemoSelector,
    demonstration_study,
    induce_pattern,
    make_pool,
    parse_demonstrations,
    pattern_learning_responder,
    render_examples,
    value_span,
)
from credit_risk.llm.extraction import FIELD_BY_NAME, extract_fields


@pytest.fixture(scope="module")
def pool():
    sample = make_applications(60, seed=11)
    return make_pool(sample.texts, sample.gold, sample.evidence)


def test_evidence_quotes_occur_in_text():
    sample = make_applications(40, seed=3)
    for text, gold, quotes in zip(sample.texts, sample.gold, sample.evidence):
        assert set(quotes) == {k for k, v in gold.items() if v is not None}
        assert all(q in text for q in quotes.values())


def test_value_span_picks_the_stated_value():
    spec = FIELD_BY_NAME["late_60_89"]
    quote = "I was two months behind once."
    start, end = value_span(spec, 1.0, quote)
    assert quote[start:end] == "once"
    pct = FIELD_BY_NAME["rev_util"]
    quote = "My balances sit near 28% of what I can borrow."
    assert quote[slice(*value_span(pct, 0.28, quote))] == "28%"


def test_induced_pattern_generalizes_the_number_only():
    spec = FIELD_BY_NAME["monthly_debt"]
    pattern = induce_pattern(
        spec, 580.0, "About $580 of each month goes to what I owe."
    )
    match = pattern.search("Hi. About $1,920 of each month goes to what I owe. Bye.")
    assert match and match.group(1) == "$1,920"
    assert not pattern.search("About $1,920 of each month goes to rent.")
    assert induce_pattern(FIELD_BY_NAME["purpose"], "car", "A car.") is None


def test_render_and_parse_round_trip(pool):
    block = render_examples(pool[:2])
    parsed = parse_demonstrations(block)
    assert [t for t, _ in parsed] == [pool[0].text, pool[1].text]
    assert parsed[0][1] == json.loads(json.dumps(pool[0].fields))
    assert render_examples([]) == ""


def test_selector_strategies(pool):
    selector = DemoSelector(pool, seed=0)
    text = pool[5].text
    assert selector.select(text, "zero-shot", 4) == []
    nearest = selector.select(text, "nearest", 3)
    assert len(nearest) == 3 and nearest[-1].text == text
    assert len({d.text for d in selector.select(text, "random", 4)}) == 4
    with pytest.raises(ValueError):
        selector.select(text, "best", 2)


def test_learner_uses_demonstrations():
    demo = Demonstration(
        "My age is 41. I have 3 open credit accounts.",
        {"age": {"value": 41, "evidence": "My age is 41."}},
    )
    client = MockLLM(pattern_learning_responder)
    text = "My age is 57. I have 2 open credit accounts."
    assert extract_fields(text, client).values["age"] is None
    with_demo = extract_fields(text, client, examples=render_examples([demo]))
    assert with_demo.values["age"] == 57 and not with_demo.rejected


def test_study_orders_strategies(pool):
    test = make_applications(60, seed=12)
    table = demonstration_study(test.texts, test.gold, pool, shots=(2,))
    acc = table.set_index("strategy")["field accuracy"]
    assert acc["nearest"] >= acc["random"] >= acc["zero-shot"]
    tokens = table.set_index("strategy")["prompt tokens"]
    assert tokens["random"] > tokens["zero-shot"]
    assert table["hallucination rate"].max() == 0.0
