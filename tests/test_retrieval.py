import numpy as np
import pytest

from credit_risk.llm.retrieval import (
    BM25Retriever,
    Chunk,
    HybridRetriever,
    LsaRetriever,
    TfidfRetriever,
    chunk_markdown,
    compare_retrievers,
    default_retrievers,
    evaluate_retriever,
    load_eval_queries,
    load_policy_corpus,
    stem,
    tokenize,
)


@pytest.fixture(scope="module")
def corpus():
    return load_policy_corpus()


def test_chunking():
    text = "# T\nintro\n## A-1 First\nbody one\n## A-2 Second\nbody two\n"
    chunks = chunk_markdown(text, "x.md")
    assert [c.id for c in chunks] == ["A-1", "A-2"]
    assert chunks[1].title == "Second" and chunks[1].text == "body two"


def test_corpus_ids_unique(corpus):
    ids = [c.id for c in corpus]
    assert len(ids) == len(set(ids)) >= 10


def test_eval_queries_reference_existing_ids(corpus):
    ids = {c.id for c in corpus}
    for q in load_eval_queries():
        assert set(q["relevant"]) <= ids


def _lexical():
    return [q for q in load_eval_queries() if q.get("kind", "lexical") == "lexical"]


def test_tfidf_retrieval_quality(corpus):
    # Regression guard on the queries that reuse the policy wording.
    metrics = evaluate_retriever(TfidfRetriever(corpus), _lexical(), k=3)
    assert metrics["recall@3"] >= 0.8
    assert metrics["mrr"] >= 0.75


def test_query_set_has_both_kinds():
    kinds = {q.get("kind", "lexical") for q in load_eval_queries()}
    assert kinds == {"lexical", "paraphrase"}


def test_tokenizer_stems_and_drops_stopwords():
    assert stem("payments") == "payment" and stem("utilities") == "utility"
    assert stem("business") == "business" and stem("is") == "is"
    assert tokenize("What are the Payments?") == ["payment"]


def _toy():
    return [
        Chunk("A", "Cars", "car loan vehicle purchase dealer", "t"),
        Chunk("B", "Homes", "mortgage house property purchase", "t"),
        Chunk("C", "Cards", "credit card balance limit utilization", "t"),
    ]


def test_bm25_ranks_matching_chunk_first():
    retriever = BM25Retriever(_toy())
    hits = retriever.search("vehicle loan", k=3)
    assert hits[0][0].id == "A" and hits[0][1] > hits[1][1]
    assert retriever.scores("unrelated words").sum() == 0


def test_bm25_length_normalization():
    chunks = [
        Chunk("S", "s", "income", "t"),
        Chunk("L", "l", "income " + "filler " * 40, "t"),
    ]
    assert BM25Retriever(chunks).search("income", k=1)[0][0].id == "S"
    assert np.ptp(BM25Retriever(chunks, b=0.0).scores("income")) == 0


def test_rrf_fusion_matches_hand_computation():
    toy = _toy()

    class Fixed:
        def __init__(self, order):
            self.chunks = toy
            self.order = order

        def search(self, query, k=3):
            by = {c.id: c for c in toy}
            return [(by[i], 0.0) for i in self.order][:k]

    fused = HybridRetriever([Fixed("ABC"), Fixed("CAB")], c=1.0).search("q", k=3)
    # A: 1/2 + 1/3, C: 1/4 + 1/2, B: 1/3 + 1/4
    assert [c.id for c, _ in fused] == ["A", "C", "B"]
    assert fused[0][1] == pytest.approx(1 / 2 + 1 / 3)
    weighted = HybridRetriever([Fixed("ABC"), Fixed("CAB")], [1.0, 3.0], c=1.0)
    assert weighted.search("q", k=1)[0][0].id == "C"


def test_hybrid_validates_arguments(corpus):
    with pytest.raises(ValueError):
        HybridRetriever([])
    with pytest.raises(ValueError):
        HybridRetriever([TfidfRetriever(corpus)], weights=[1.0, 2.0])


def test_lsa_retriever_quality(corpus):
    metrics = evaluate_retriever(LsaRetriever(corpus), _lexical(), k=3)
    assert metrics["recall@3"] >= 0.8


def test_compare_retrievers_table(corpus):
    queries = load_eval_queries()
    table = compare_retrievers(default_retrievers(corpus), queries, "tfidf", n_boot=200)
    base = table.set_index("retriever").loc["tfidf"]
    assert base["mrr diff"] == 0 and base["diff lo"] == 0
    assert {"recall@3 paraphrase", "mrr lexical"} <= set(table.columns)
    hybrid = table.set_index("retriever").loc["hybrid bm25+dense"]
    assert hybrid["recall@3 lexical"] >= base["recall@3 lexical"]
    assert hybrid["diff lo"] <= hybrid["mrr diff"] <= hybrid["diff hi"]


def test_embedding_retriever(corpus):
    pytest.importorskip("sentence_transformers")
    from credit_risk.llm.retrieval import EmbeddingRetriever

    metrics = evaluate_retriever(EmbeddingRetriever(corpus), load_eval_queries(), k=3)
    assert metrics["recall@3"] >= 0.7
