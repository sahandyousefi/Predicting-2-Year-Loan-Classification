import pytest

from credit_risk.llm.chunking import (
    chunk_words,
    chunking_study,
    default_strategies,
    parent_id,
    score_query,
    sentence_windows,
    split_sentences,
    word_windows,
)
from credit_risk.llm.retrieval import Chunk, load_eval_queries, load_policy_corpus

SECTION = Chunk("S-1", "Heading", "One two three four five six seven.", "x.md")


@pytest.fixture(scope="module")
def corpus():
    return load_policy_corpus()


def test_word_windows_cover_text_without_crossing_sections():
    chunks = word_windows([SECTION], size=3, overlap=1)
    assert [c.id for c in chunks] == ["S-1#0", "S-1#1", "S-1#2"]
    assert chunks[0].text == "One two three" and chunks[-1].text.endswith("seven.")
    assert all(c.title == "Heading" for c in chunks)


def test_word_windows_reject_bad_overlap():
    with pytest.raises(ValueError):
        word_windows([SECTION], size=3, overlap=3)


def test_short_section_gives_one_window():
    assert len(word_windows([SECTION], size=50, overlap=10)) == 1
    assert len(sentence_windows([SECTION], size=3)) == 1


def test_sentence_split_keeps_decimals():
    text = "The ratio is 0.43 at most. Exceptions need a reason. 90 days applies."
    assert split_sentences(text) == [
        "The ratio is 0.43 at most.",
        "Exceptions need a reason.",
        "90 days applies.",
    ]


def test_sentence_windows_and_heading_option():
    section = Chunk("S-2", "Head", "A b. C d. E f.", "x.md")
    pairs = sentence_windows([section], size=2, stride=1)
    assert [c.text for c in pairs] == ["A b. C d.", "C d. E f."]
    bare = sentence_windows([section], keep_title=False)
    assert len(bare) == 3 and all(c.title == "" for c in bare)


def test_parent_id():
    assert parent_id("POL-3#2") == "POL-3" and parent_id("POL-3") == "POL-3"


def test_score_query_counts_sections_not_chunks():
    ranked = [
        Chunk("A#0", "", "w " * 10, "x"),
        Chunk("A#1", "", "w " * 10, "x"),
        Chunk("B#0", "", "w " * 10, "x"),
    ]
    res = score_query(ranked, {"B"}, k=2, budget=30)
    assert res.recall == 0.0 and res.rr == pytest.approx(1 / 3)
    assert res.context_words == 20 and res.recall_budget == 1.0


def test_strategies_preserve_every_word(corpus):
    total = sum(len(c.text.split()) for c in corpus)
    for name, strategy in default_strategies().items():
        chunks = strategy(corpus)
        assert {parent_id(c.id) for c in chunks} == {c.id for c in corpus}, name
        assert sum(len(c.text.split()) for c in chunks) >= total, name


def test_chunking_study_table(corpus):
    table = chunking_study(corpus, load_eval_queries(), n_boot=200)
    assert list(table["strategy"])[0] == "section"
    base = table.iloc[0]
    assert base["mrr diff"] == 0.0 and base["recall@3"] >= 0.7
    small = table.set_index("strategy").loc["sentence"]
    assert small["context words"] < base["context words"]
    assert (
        (table["diff lo"] <= table["mrr diff"])
        & (table["mrr diff"] <= table["diff hi"])
    ).all()
    assert chunk_words(corpus[0]) > len(corpus[0].text.split())
