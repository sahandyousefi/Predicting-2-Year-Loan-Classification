"""Retrieval over the credit policy.

Four retrievers share the ``search(query, k)`` interface: character n-gram
TF-IDF, Okapi BM25 on stemmed words, a dense retriever (latent semantic
analysis offline, Sentence-BERT with the ``embed`` extra) and a hybrid that
combines ranked lists by reciprocal rank fusion.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

POLICY_DIR = Path(__file__).parent / "policy"
MANIFEST = "manifest.json"
EVAL_FILE = Path(__file__).parent / "eval" / "retrieval_queries.yaml"


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    text: str
    source: str


def chunk_markdown(text: str, source: str) -> list[Chunk]:
    """One chunk per second-level section whose heading starts with an id."""
    chunks = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        heading, _, body = block.partition("\n")
        match = re.match(r"(\S+)\s+(.*)", heading.strip())
        if match:
            chunks.append(Chunk(match.group(1), match.group(2), body.strip(), source))
    return chunks


def section_fingerprint(chunk: Chunk) -> str:
    """SHA-256 of the id, title and text of a section, whitespace aside."""
    content = "\n".join(
        " ".join(v.split()) for v in (chunk.id, chunk.title, chunk.text)
    )
    return hashlib.sha256(content.encode()).hexdigest()


def corpus_manifest(chunks: Sequence[Chunk]) -> dict[str, str]:
    """Fingerprint of every section by id, to be stored with the approval."""
    if len({c.id for c in chunks}) != len(chunks):
        raise ValueError("section ids must be unique")
    return {c.id: section_fingerprint(c) for c in chunks}


def split_by_manifest(
    chunks: Sequence[Chunk], manifest: dict[str, str]
) -> tuple[list[Chunk], list[Chunk]]:
    """Sections that match the approved text, and the others."""
    approved: list[Chunk] = []
    rejected: list[Chunk] = []
    for chunk in chunks:
        match = manifest.get(chunk.id) == section_fingerprint(chunk)
        (approved if match else rejected).append(chunk)
    return approved, rejected


def load_policy_corpus(
    directory: Path = POLICY_DIR, verify: bool = True
) -> list[Chunk]:
    """Sections of every policy file in ``directory``.

    If the directory has a manifest, sections that are new or differ from the
    approved text are left out and logged, so that altered text cannot reach a
    prompt. ``verify=False`` loads them all, for example to approve a revision.
    """
    chunks = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(chunk_markdown(path.read_text(), path.name))
    manifest = directory / MANIFEST
    if not verify or not manifest.exists():
        return chunks
    approved, rejected = split_by_manifest(chunks, json.loads(manifest.read_text()))
    if rejected:
        logger.warning(
            "policy sections not in the manifest were left out: %s",
            ", ".join(c.id for c in rejected),
        )
    return approved


class Retriever(Protocol):
    chunks: list[Chunk]

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]: ...


class TfidfRetriever:
    """Sparse lexical retrieval on character n-grams, robust to word forms."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(
            [f"{c.title}. {c.text}" for c in chunks]
        )

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


class EmbeddingRetriever:
    """Dense retrieval with a Sentence-BERT model (``embed`` extra)."""

    def __init__(self, chunks: list[Chunk], model: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.encoder = SentenceTransformer(model)
        self.matrix = self.encoder.encode(
            [f"{c.title}. {c.text}" for c in chunks], normalize_embeddings=True
        )

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.encoder.encode([query], normalize_embeddings=True)[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


STOPWORDS = frozenset(
    (
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    )
)
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def stem(word: str) -> str:
    """Light suffix stripping, enough to match plurals and verb forms."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith("ss"):
                return word
            return word[: len(word) - len(suffix)] + repl
    return word


def tokenize(text: str) -> list[str]:
    """Lower-cased, stemmed word tokens without stopwords."""
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    """Okapi BM25 on stemmed word tokens (Robertson and Zaragoza, 2009).

    The score of chunk :math:`d` for query :math:`q` is

    .. math::
        \\sum_{t \\in q} \\mathrm{idf}(t)
        \\frac{f_{t,d}(k_1 + 1)}{f_{t,d} + k_1(1 - b + b\\,|d| / \\overline{|d|})}

    with :math:`\\mathrm{idf}(t) = \\log(1 + (N - n_t + 0.5)/(n_t + 0.5))`,
    which stays positive for terms that occur in most chunks.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(f"{c.title}. {c.text}")) for c in chunks]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = float(self.lengths.mean())
        df = Counter(t for d in self.docs for t in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - m + 0.5) / (m + 0.5)) for t, m in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.chunks))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avg_len)
        for term in set(tokenize(query)):
            if term not in self.idf:
                continue
            tf = np.array([d.get(term, 0) for d in self.docs], dtype=float)
            out += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


class LsaRetriever:
    """Dense retrieval in a latent semantic space (Deerwester et al., 1990).

    Word TF-IDF vectors are projected on the leading singular vectors of the
    chunk-term matrix, so a query can match a chunk through co-occurring
    terms it does not share. It is the offline dense retriever; with the
    ``embed`` extra, :class:`EmbeddingRetriever` takes its place.
    """

    def __init__(self, chunks: list[Chunk], n_components: int = 8, seed: int = 0):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True
        )
        tfidf = self.vectorizer.fit_transform([f"{c.title}. {c.text}" for c in chunks])
        rank = max(1, min(n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(rank, random_state=seed)
        self.matrix = self._unit(self.svd.fit_transform(tfidf))

    @staticmethod
    def _unit(x: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norm > 0, norm, 1.0)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self._unit(self.svd.transform(self.vectorizer.transform([query])))[0]
        scores = self.matrix @ q
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


class HybridRetriever:
    """Reciprocal rank fusion of several retrievers (Cormack et al., 2009).

    Each chunk scores :math:`\\sum_m w_m / (c + r_m)`, where :math:`r_m` is its
    rank in the full list of retriever :math:`m`. Fusing ranks rather than
    scores needs no calibration between a BM25 score and a cosine similarity.
    """

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        weights: Sequence[float] | None = None,
        c: float = 60.0,
    ) -> None:
        if not retrievers:
            raise ValueError("at least one retriever is required")
        self.retrievers = list(retrievers)
        self.weights = list(weights or [1.0] * len(self.retrievers))
        if len(self.weights) != len(self.retrievers):
            raise ValueError("one weight per retriever is required")
        self.c = c
        self.chunks = self.retrievers[0].chunks

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for retriever, w in zip(self.retrievers, self.weights):
            for rank, (chunk, _) in enumerate(
                retriever.search(query, k=len(self.chunks)), 1
            ):
                fused[chunk.id] = fused.get(chunk.id, 0.0) + w / (self.c + rank)
                by_id[chunk.id] = chunk
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(by_id[cid], score) for cid, score in ranked]


def dense_retriever(chunks: list[Chunk]) -> Retriever:
    """Sentence-BERT when the ``embed`` extra is installed, otherwise LSA."""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return LsaRetriever(chunks)
    return EmbeddingRetriever(chunks)


def load_eval_queries(path: Path = EVAL_FILE) -> list[dict]:
    return yaml.safe_load(path.read_text())


def evaluate_retriever(
    retriever: Retriever, queries: list[dict], k: int = 3
) -> dict[str, float]:
    """Recall@k (share of relevant ids found in the top k) and MRR."""
    table = per_query_metrics(retriever, queries, k)
    return {
        f"recall@{k}": float(table["recall"].mean()),
        "mrr": float(table["rr"].mean()),
    }


def per_query_metrics(
    retriever: Retriever, queries: list[dict], k: int = 3
) -> pd.DataFrame:
    """Recall at ``k`` and reciprocal rank of the first relevant chunk per query."""
    rows = []
    for item in queries:
        relevant = set(item["relevant"])
        ranked = [c.id for c, _ in retriever.search(item["query"], k=len(relevant) + 9)]
        first = next((i for i, cid in enumerate(ranked, 1) if cid in relevant), None)
        rows.append(
            {
                "query": item["query"],
                "kind": item.get("kind", "lexical"),
                "recall": len(relevant & set(ranked[:k])) / len(relevant),
                "rr": 1 / first if first else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compare_retrievers(
    retrievers: dict[str, Retriever],
    queries: list[dict],
    baseline: str,
    k: int = 3,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Recall@k and MRR per retriever and query kind, against a baseline.

    The MRR difference to the baseline is paired by query; its interval is a
    percentile bootstrap over queries.
    """
    tables = {name: per_query_metrics(r, queries, k) for name, r in retrievers.items()}
    base = tables[baseline]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(base), size=(n_boot, len(base)))
    rows = []
    for name, table in tables.items():
        diff = table["rr"].to_numpy() - base["rr"].to_numpy()
        boot = diff[idx].mean(axis=1)
        row: dict[str, object] = {"retriever": name}
        for kind in sorted(table["kind"].unique()):
            part = table[table["kind"] == kind]
            row[f"recall@{k} {kind}"] = part["recall"].mean()
            row[f"mrr {kind}"] = part["rr"].mean()
        row[f"recall@{k}"] = table["recall"].mean()
        row["mrr"] = table["rr"].mean()
        row["mrr diff"] = diff.mean()
        row["diff lo"], row["diff hi"] = np.quantile(boot, [0.025, 0.975])
        rows.append(row)
    return pd.DataFrame(rows)


def default_retrievers(chunks: list[Chunk]) -> dict[str, Retriever]:
    """The retrievers compared by ``credit-risk retrieval-eval``."""
    tfidf, bm25, dense = (
        TfidfRetriever(chunks),
        BM25Retriever(chunks),
        dense_retriever(chunks),
    )
    return {
        "tfidf": tfidf,
        "bm25": bm25,
        "dense": dense,
        "hybrid bm25+dense": HybridRetriever([bm25, dense]),
        "hybrid tfidf+bm25+dense": HybridRetriever([tfidf, bm25, dense]),
    }
