"""Question answering over the credit policy with claim-level faithfulness.

The model answers a question from retrieved policy sections and must return
its answer as a list of atomic claims, each citing the sections it rests on.
Every claim is then scored against the text of the sections it cites, in the
spirit of atomic fact evaluation (Min et al., 2023):

* ``invalid_citation``: a cited id was not among the retrieved sections;
* ``no_citation``: the claim cites nothing;
* ``unsupported``: a number in the claim is absent from the cited text, or
  too few of its content words appear there;
* ``supported``: otherwise.

The lexical check catches changed thresholds, invented numbers and claims
about topics the cited section does not cover. It does not detect a negation
or a reversed condition that reuses the section's words, so an optional LLM
judge can be added as a second check. Faithfulness is the share of supported
claims. Questions the policy does not cover should be declined; abstention is
scored separately.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from credit_risk.llm.client import LLMClient
from credit_risk.llm.extraction import numbers_in
from credit_risk.llm.notices import parse_json
from credit_risk.llm.prompts import load_prompt
from credit_risk.llm.retrieval import Chunk, Retriever

EVAL_FILE = Path(__file__).parent / "eval" / "policy_questions.yaml"

LABELS = ("supported", "unsupported", "no_citation", "invalid_citation")

Judge = Callable[[str, Sequence[Chunk]], bool]

_TOKEN = re.compile(r"[a-z]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_STOP = ENGLISH_STOP_WORDS | {"policy", "applicant", "applicants", "section"}


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in _TOKEN.findall(text.lower()) if w not in _STOP}


def _numbers(text: str) -> set[float]:
    # Zero comes from words such as "no" and "never" and is not a threshold.
    return {v for v, _ in numbers_in(text) if v != 0}


@dataclass(frozen=True)
class ClaimScore:
    text: str
    citations: tuple[str, ...]
    label: str
    coverage: float
    missing_numbers: tuple[float, ...] = ()


@dataclass
class PolicyAnswer:
    question: str
    retrieved: list[str]
    answerable: bool | None
    answer: str
    claims: list[ClaimScore]
    errors: list[str] = field(default_factory=list)
    prompt_fingerprint: str = ""

    @property
    def faithfulness(self) -> float:
        """Share of supported claims; NaN when there are none."""
        if not self.claims:
            return float("nan")
        return sum(c.label == "supported" for c in self.claims) / len(self.claims)

    @property
    def cited(self) -> set[str]:
        return {cid for c in self.claims for cid in c.citations}


def score_claim(
    text: str,
    citations: Sequence[str],
    sections: dict[str, Chunk],
    min_coverage: float = 0.6,
    judge: Judge | None = None,
) -> ClaimScore:
    """Label one claim against the sections it cites."""
    cites = tuple(str(c) for c in citations)
    if not cites:
        return ClaimScore(text, cites, "no_citation", 0.0)
    if any(c not in sections for c in cites):
        return ClaimScore(text, cites, "invalid_citation", 0.0)

    cited = [sections[c] for c in cites]
    source = " ".join(f"{c.title}. {c.text}" for c in cited)
    words = content_words(text)
    coverage = len(words & content_words(source)) / len(words) if words else 0.0
    missing = tuple(sorted(_numbers(text) - _numbers(source)))
    supported = not missing and coverage >= min_coverage
    if supported and judge is not None:
        supported = judge(text, cited)
    label = "supported" if supported else "unsupported"
    return ClaimScore(text, cites, label, round(coverage, 4), missing)


def _format_sections(chunks: Sequence[Chunk]) -> str:
    return "\n".join(f"[{c.id}] {c.title}: {c.text}" for c in chunks)


def answer_question(
    question: str,
    retriever: Retriever,
    client: LLMClient,
    k: int = 3,
    min_coverage: float = 0.6,
    judge: Judge | None = None,
) -> PolicyAnswer:
    """Answer a policy question from the top ``k`` sections and score it."""
    chunks = [c for c, _ in retriever.search(question, k=k)]
    sections = {c.id: c for c in chunks}
    prompt = load_prompt("policy_qa")
    system, user = prompt.render(question=question, policy=_format_sections(chunks))
    response = client.complete(system, user, temperature=0.0, json_mode=True)
    ids = list(sections)
    try:
        output = parse_json(response.text)
    except (json.JSONDecodeError, ValueError) as exc:
        return PolicyAnswer(
            question, ids, None, "", [], [f"invalid JSON: {exc}"], prompt.fingerprint
        )

    errors = [
        f"missing key '{key}'" for key in ("answerable", "claims") if key not in output
    ]
    claims = []
    for item in output.get("claims") or []:
        if not isinstance(item, dict) or "text" not in item:
            errors.append("claim without text")
            continue
        claims.append(
            score_claim(
                str(item["text"]),
                item.get("citations") or [],
                sections,
                min_coverage,
                judge,
            )
        )
    answerable = output.get("answerable")
    if answerable is True and not claims:
        errors.append("answerable without claims")
    return PolicyAnswer(
        question,
        ids,
        bool(answerable) if answerable is not None else None,
        str(output.get("answer", "")),
        claims,
        errors,
        prompt.fingerprint,
    )


def extractive_responder(min_overlap: int = 3) -> Callable[[str, str], str]:
    """Offline baseline: quote the policy sentences closest to the question.

    Each sentence of the excerpts in the prompt is scored by the number of
    content words it shares with the question; the best sentence of each of
    the two best sections becomes a claim. If no sentence shares at least
    ``min_overlap`` words the question is declined. Quoting makes the
    baseline faithful by construction, so it tests the scorer and the
    abstention rule, not generation.
    """

    def respond(system: str, user: str) -> str:
        question = re.search(r"Question\s*\n(.*?)\n", user, re.S)
        q_words = content_words(question.group(1) if question else "")
        scored = []
        for cid, body in re.findall(r"^\[(\S+?)\] (.*)$", user, re.M):
            for sentence in _SENTENCE.split(body):
                overlap = len(q_words & content_words(sentence))
                scored.append((overlap, cid, sentence.strip()))
        scored.sort(key=lambda t: -t[0])
        claims: list[dict[str, Any]] = []
        used: set[str] = set()
        for overlap, cid, sentence in scored:
            if overlap < min_overlap or cid in used or len(claims) == 2:
                continue
            claims.append({"text": sentence, "citations": [cid]})
            used.add(cid)
        return json.dumps(
            {
                "answerable": bool(claims),
                "answer": " ".join(str(c["text"]) for c in claims),
                "claims": claims,
            }
        )

    return respond


def llm_judge(client: LLMClient) -> Judge:
    """Claim verification by a second model call that sees only the claim and
    the cited sections."""
    prompt = load_prompt("claim_judge")

    def judge(claim: str, cited: Sequence[Chunk]) -> bool:
        system, user = prompt.render(claim=claim, policy=_format_sections(cited))
        response = client.complete(system, user, temperature=0.0, json_mode=True)
        try:
            verdict = parse_json(response.text).get("verdict", "")
        except (json.JSONDecodeError, ValueError):
            return False
        return str(verdict).lower() == "supported"

    return judge


def load_policy_questions(path: Path = EVAL_FILE) -> list[dict[str, Any]]:
    return yaml.safe_load(path.read_text())


def evaluate_policy_qa(
    client: LLMClient,
    retriever: Retriever,
    questions: list[dict[str, Any]] | None = None,
    k: int = 3,
    judge: Judge | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Faithfulness, citation precision, key-fact recall and abstention.

    Each evaluation item has a ``question``, the ``relevant`` section ids
    (empty when the policy does not answer it) and ``facts``, short strings
    that a correct answer must contain.
    """
    questions = questions or load_policy_questions()
    rows = []
    for item in questions:
        result = answer_question(item["question"], retriever, client, k, judge=judge)
        relevant = set(item.get("relevant") or [])
        text = " ".join(c.text for c in result.claims).lower()
        facts = item.get("facts") or []
        rows.append(
            {
                "question": item["question"],
                "answerable_gold": bool(relevant),
                "answered": bool(result.answerable and result.claims),
                "faithfulness": result.faithfulness,
                "n_claims": len(result.claims),
                "citation_precision": (
                    len(result.cited & relevant) / len(result.cited)
                    if result.cited and relevant
                    else np.nan
                ),
                "fact_recall": (
                    sum(f.lower() in text for f in facts) / len(facts)
                    if facts
                    else np.nan
                ),
                "valid": not result.errors,
            }
        )

    def mean(key: str, rows_: list[dict[str, Any]]) -> float:
        values = [r[key] for r in rows_ if not np.isnan(r[key])]
        return round(float(np.mean(values)), 4) if values else float("nan")

    answerable = [r for r in rows if r["answerable_gold"]]
    unanswerable = [r for r in rows if not r["answerable_gold"]]
    answered = [r for r in rows if r["answered"]]
    claims = sum(r["n_claims"] for r in rows)
    supported = sum(r["faithfulness"] * r["n_claims"] for r in rows if r["n_claims"])
    summary = {
        "n_questions": len(rows),
        "claim_faithfulness": round(supported / claims, 4) if claims else float("nan"),
        "answer_faithfulness": mean("faithfulness", answered),
        "citation_precision": mean("citation_precision", answered),
        "fact_recall": mean("fact_recall", answerable),
        "answer_rate": round(float(np.mean([r["answered"] for r in answerable])), 4)
        if answerable
        else float("nan"),
        "abstention_rate": round(
            float(np.mean([not r["answered"] for r in unanswerable])), 4
        )
        if unanswerable
        else float("nan"),
        "format_compliance": round(float(np.mean([r["valid"] for r in rows])), 4),
    }
    return summary, rows


class FullContext:
    """Every section in document order: the policy is given in full."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        return [(c, 1.0) for c in self.chunks]


def answer_correct(row: dict[str, Any]) -> bool:
    """All key facts present for a covered question; declined otherwise."""
    if row["answerable_gold"]:
        return bool(row["answered"]) and row["fact_recall"] == 1.0
    return not row["answered"]


def context_recall(
    retriever: Retriever, queries: Sequence[dict[str, Any]], k: int
) -> float:
    """Mean share of the relevant sections that reach the prompt.

    It bounds answer accuracy for any reader: a fact in a section that was not
    retrieved cannot be cited. Queries without relevant sections are skipped.
    """
    shares = []
    for item in queries:
        relevant = set(item.get("relevant") or [])
        if relevant:
            shown = {c.id for c, _ in retriever.search(item["question"], k=k)}
            shares.append(len(shown & relevant) / len(relevant))
    return float(np.mean(shares)) if shares else float("nan")


def context_study(
    client: LLMClient,
    retrievers: dict[str, Retriever],
    chunks: list[Chunk],
    ks: Sequence[int] = (1, 2, 3, 5),
    questions: list[dict[str, Any]] | None = None,
    paraphrases: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Retrieval of the top ``k`` sections against the full policy in the prompt.

    Answer accuracy counts a covered question as correct when every key fact
    is in the claims and an uncovered one when it is declined. Context recall
    is reported on the policy questions and on ``paraphrases``, questions
    worded away from the section they need (items with ``question`` and
    ``relevant``). Prompt tokens are the mean per question, from the usage
    log.
    """
    from credit_risk.llm.client import RetryingClient

    questions = questions or load_policy_questions()
    runs: list[tuple[str, Retriever, int]] = [
        (name, retriever, k) for name, retriever in retrievers.items() for k in ks
    ]
    runs.append(("full policy", FullContext(chunks), len(chunks)))
    rows = []
    for name, retriever, k in runs:
        wrapped = RetryingClient(client)
        summary, detail = evaluate_policy_qa(wrapped, retriever, questions, k=k)
        usage = wrapped.usage.summary()
        row = {
            "context": name,
            "sections": k,
            "context recall": context_recall(retriever, questions, k),
        }
        if paraphrases:
            row["context recall, paraphrases"] = context_recall(
                retriever, paraphrases, k
            )
        row.update(
            {
                "answer accuracy": float(np.mean([answer_correct(r) for r in detail])),
                "fact recall": summary["fact_recall"],
                "abstention": summary["abstention_rate"],
                "claim faithfulness": summary["claim_faithfulness"],
                "citation precision": summary["citation_precision"],
                "prompt tokens": usage["prompt_tokens"] / max(usage["calls"], 1),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)
