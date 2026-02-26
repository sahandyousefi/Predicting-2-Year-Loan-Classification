"""Chunking strategies for policy retrieval and their evaluation.

A chunking strategy turns the policy sections into the units a retriever
ranks. Whole sections are the baseline; fixed word windows with overlap and
sentence windows give smaller units. Each sub-chunk keeps the id of its parent
section with a ``#<n>`` suffix, so relevance is judged against the same
section labels for every strategy.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from credit_risk.llm.retrieval import (
    BM25Retriever,
    Chunk,
    LsaRetriever,
    Retriever,
    TfidfRetriever,
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def parent_id(chunk_id: str) -> str:
    """Section id of a chunk, without the ``#<n>`` suffix of a sub-chunk."""
    return chunk_id.split("#", 1)[0]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def _sub_chunks(section: Chunk, pieces: list[str], keep_title: bool) -> list[Chunk]:
    title = section.title if keep_title else ""
    return [
        replace(section, id=f"{section.id}#{i}", title=title, text=piece)
        for i, piece in enumerate(pieces)
    ]


def word_windows(
    sections: Sequence[Chunk], size: int, overlap: int = 0, keep_title: bool = True
) -> list[Chunk]:
    """Windows of ``size`` words that start every ``size - overlap`` words.

    The last window of a section ends at the section end, so no window crosses
    a section boundary and no words are dropped.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    stride = size - overlap
    out: list[Chunk] = []
    for section in sections:
        words = section.text.split()
        starts = list(range(0, max(len(words) - overlap, 1), stride))
        pieces = [" ".join(words[s : s + size]) for s in starts]
        out.extend(_sub_chunks(section, pieces, keep_title))
    return out


def sentence_windows(
    sections: Sequence[Chunk], size: int = 1, stride: int = 1, keep_title: bool = True
) -> list[Chunk]:
    """Windows of ``size`` consecutive sentences, starting every ``stride``."""
    if size < 1 or not 1 <= stride <= size:
        raise ValueError("need size >= 1 and 1 <= stride <= size")
    out: list[Chunk] = []
    for section in sections:
        sentences = split_sentences(section.text)
        starts = list(range(0, max(len(sentences) - size + stride, 1), stride))
        pieces = [" ".join(sentences[s : s + size]) for s in starts]
        out.extend(_sub_chunks(section, pieces, keep_title))
    return out


Strategy = Callable[[Sequence[Chunk]], list[Chunk]]


def default_strategies() -> dict[str, Strategy]:
    """The strategies compared by ``credit-risk chunking-study``."""
    return {
        "section": list,
        "words 20, overlap 5": lambda s: word_windows(s, 20, 5),
        "words 40, overlap 10": lambda s: word_windows(s, 40, 10),
        "sentence": lambda s: sentence_windows(s, 1, 1),
        "two sentences, stride 1": lambda s: sentence_windows(s, 2, 1),
        "sentence, no heading": lambda s: sentence_windows(s, 1, 1, keep_title=False),
    }


RETRIEVERS: dict[str, Callable[[list[Chunk]], Retriever]] = {
    "tfidf": TfidfRetriever,
    "bm25": BM25Retriever,
    "lsa": LsaRetriever,
}


def chunk_words(chunk: Chunk) -> int:
    """Words a chunk adds to the prompt, heading included."""
    return len(chunk.title.split()) + len(chunk.text.split())


@dataclass(frozen=True)
class QueryResult:
    recall: float
    rr: float
    context_words: int
    recall_budget: float


def score_query(
    ranked: Sequence[Chunk], relevant: set[str], k: int, budget: int
) -> QueryResult:
    """Section-level recall and reciprocal rank of a ranked list of chunks.

    The context is the top ``k`` chunks. ``recall_budget`` instead fills the
    context in rank order until ``budget`` words, which compares strategies
    at equal prompt length rather than at an equal number of chunks.
    """
    top = ranked[:k]
    found = {parent_id(c.id) for c in top} & relevant
    first = next(
        (i for i, c in enumerate(ranked, 1) if parent_id(c.id) in relevant), None
    )
    used, in_budget = 0, set()
    for chunk in ranked:
        n = chunk_words(chunk)
        if used + n > budget and used > 0:
            break
        used += n
        in_budget.add(parent_id(chunk.id))
    return QueryResult(
        recall=len(found) / len(relevant),
        rr=1 / first if first else 0.0,
        context_words=sum(chunk_words(c) for c in top),
        recall_budget=len(in_budget & relevant) / len(relevant),
    )


def evaluate_strategy(
    retriever: Retriever, queries: Sequence[dict], k: int = 3, budget: int = 120
) -> pd.DataFrame:
    """One row per query with recall@k, reciprocal rank and context length."""
    n = len(retriever.chunks)
    rows = []
    for item in queries:
        ranked = [c for c, _ in retriever.search(item["query"], k=n)]
        res = score_query(ranked, set(item["relevant"]), k, budget)
        rows.append(
            {
                "query": item["query"],
                "kind": item.get("kind", "lexical"),
                "recall": res.recall,
                "rr": res.rr,
                "context_words": res.context_words,
                "recall_budget": res.recall_budget,
            }
        )
    return pd.DataFrame(rows)


def chunking_study(
    sections: Sequence[Chunk],
    queries: Sequence[dict],
    strategies: dict[str, Strategy] | None = None,
    retriever: str = "bm25",
    k: int = 3,
    budget: int = 120,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Recall@k, MRR and context length per chunking strategy.

    The MRR difference to whole sections is paired by query, with a
    percentile bootstrap interval over queries.
    """
    strategies = strategies or default_strategies()
    build = RETRIEVERS[retriever]
    tables = {}
    sizes = {}
    for name, strategy in strategies.items():
        chunks = strategy(sections)
        tables[name] = evaluate_strategy(build(chunks), queries, k, budget)
        sizes[name] = (len(chunks), float(np.mean([chunk_words(c) for c in chunks])))
    base_name = next(iter(tables))
    base = tables[base_name]["rr"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(base), (n_boot, len(base)))
    rows = []
    for name, table in tables.items():
        diff = table["rr"].to_numpy() - base
        lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
        rows.append(
            {
                "strategy": name,
                "chunks": sizes[name][0],
                "words per chunk": sizes[name][1],
                f"recall@{k} lexical": _mean(table, "lexical", "recall"),
                f"recall@{k} paraphrase": _mean(table, "paraphrase", "recall"),
                f"recall@{k}": table["recall"].mean(),
                "mrr": table["rr"].mean(),
                "mrr diff": diff.mean(),
                "diff lo": lo,
                "diff hi": hi,
                "context words": table["context_words"].mean(),
                f"recall@{budget} words": table["recall_budget"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _mean(table: pd.DataFrame, kind: str, column: str) -> float:
    part = table.loc[table["kind"] == kind, column]
    return float(part.mean()) if len(part) else float("nan")
