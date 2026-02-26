"""Selection of demonstrations for few-shot field extraction.

Three ways to fill the examples block of the extraction prompt are compared:
none (zero-shot), ``m`` applications drawn at random from a labeled pool, and
the ``m`` pool applications nearest to the one being extracted in TF-IDF
space (Liu et al., 2022). Each demonstration shows the application and the
fields it states, with their value and quote.

Offline, :func:`pattern_learning_responder` stands in for a model that learns
from its context: it applies the rule-based baseline and then fills fields
the rules missed with patterns induced from the demonstrations in the prompt.
It answers how much the choice of demonstrations can matter when they are
the only source of the phrasings the rules lack; the gains of a real model
must be measured with a provider.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from credit_risk.llm.client import MockLLM, approx_tokens
from credit_risk.llm.extraction import (
    _NUMBER,
    FIELD_BY_NAME,
    WORD_NUMBERS,
    FieldSpec,
    numbers_in,
)
from credit_risk.llm.extraction_baseline import (
    application_from_prompt,
    rule_based_extract,
)

HEADER = (
    "Worked examples. Each shows an application and the fields it states; "
    "fields not shown are null."
)
_DEMO = re.compile(r'^Application: """(.*?)"""\nOutput: (\{.*\})$', re.M)
_ANY_NUMBER = (
    r"(?:\$?\d[\d,]*(?:\.\d+)?(?:\s*(?:k\b|thousand\b|%|percent\b))?"
    r"|\b(?:" + "|".join(sorted(WORD_NUMBERS, key=len, reverse=True)) + r")\b)"
)


@dataclass(frozen=True)
class Demonstration:
    text: str
    fields: dict[str, dict[str, Any]]

    def render(self) -> str:
        output = json.dumps({"fields": self.fields}, separators=(", ", ": "))
        return f'Application: """{self.text}"""\nOutput: {output}'


def make_pool(
    texts: Sequence[str],
    gold: Sequence[dict[str, Any]],
    evidence: Sequence[dict[str, str]],
) -> list[Demonstration]:
    """Demonstrations from labeled applications; null fields are left out."""
    pool = []
    for text, values, quotes in zip(texts, gold, evidence):
        fields = {
            name: {"value": value, "evidence": quotes[name]}
            for name, value in values.items()
            if value is not None and name in quotes
        }
        pool.append(Demonstration(text, fields))
    return pool


def render_examples(demos: Sequence[Demonstration]) -> str:
    if not demos:
        return ""
    return "\n\n".join([HEADER, *(d.render() for d in demos)])


class DemoSelector:
    """Zero-shot, random or nearest-neighbour choice of ``m`` demonstrations."""

    def __init__(self, pool: Sequence[Demonstration], seed: int = 0) -> None:
        self.pool = list(pool)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = normalize(self.vectorizer.fit_transform(d.text for d in pool))
        self.rng = np.random.default_rng(seed)

    def select(self, text: str, strategy: str, m: int) -> list[Demonstration]:
        if strategy == "zero-shot" or m == 0:
            return []
        if strategy == "random":
            idx = self.rng.choice(len(self.pool), size=m, replace=False)
            return [self.pool[i] for i in idx]
        if strategy == "nearest":
            query = normalize(self.vectorizer.transform([text]))
            scores = (self.matrix @ query.T).toarray().ravel()
            # Most similar last, next to the application.
            idx = np.argsort(-scores, kind="stable")[:m][::-1]
            return [self.pool[i] for i in idx]
        raise ValueError(f"unknown strategy '{strategy}'")


def value_span(spec: FieldSpec, value: Any, quote: str) -> tuple[int, int] | None:
    """Position in ``quote`` of the number that states ``value``."""
    for match in _NUMBER.finditer(quote):
        parsed = numbers_in(match.group(0))
        if not parsed:
            continue
        number, unit = parsed[0]
        if spec.kind == "percent":
            ok = unit == "%" and abs(number / 100 - float(value)) < 5e-3
        else:
            ok = unit != "%" and abs(number - float(value)) <= 0.5
        if ok:
            start = match.start()
            return start, start + len(match.group(0).rstrip())
    return None


def induce_pattern(spec: FieldSpec, value: Any, quote: str) -> re.Pattern | None:
    """Pattern that matches the quote with any number in place of the value."""
    if spec.kind == "category":
        return None
    span = value_span(spec, value, quote)
    if span is None:
        return None
    head = re.escape(quote[: span[0]])
    tail = re.escape(quote[span[1] :].rstrip(". "))
    return re.compile(f"{head}({_ANY_NUMBER}){tail}", re.I)


def parse_demonstrations(system: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for text, output in _DEMO.findall(system):
        try:
            out.append((text, json.loads(output)["fields"]))
        except (json.JSONDecodeError, KeyError):
            continue
    return out


def _read_value(spec: FieldSpec, raw: str) -> float | None:
    parsed = numbers_in(raw)
    if not parsed:
        return None
    number, unit = parsed[0]
    if spec.kind == "percent":
        return round(number / 100, 4) if unit == "%" else None
    return number


def pattern_learning_responder(system: str, user: str) -> str:
    """Rule-based extraction completed by patterns from the demonstrations."""
    text = application_from_prompt(user)
    output = rule_based_extract(text)
    patterns = []
    for _, fields in parse_demonstrations(system):
        for name, item in fields.items():
            spec = FIELD_BY_NAME.get(name)
            if spec is None or not item.get("evidence"):
                continue
            pattern = induce_pattern(spec, item["value"], item["evidence"])
            if pattern is not None:
                patterns.append((spec, pattern))
    for spec, pattern in patterns:
        slot = output["fields"][spec.name]
        if slot["value"] is not None:
            continue
        match = pattern.search(text)
        if match:
            value = _read_value(spec, match.group(1))
            if value is not None:
                slot["value"], slot["evidence"] = value, match.group(0)
    return json.dumps(output)


def demonstration_study(
    texts: Sequence[str],
    gold: Sequence[dict[str, Any]],
    pool: Sequence[Demonstration],
    shots: Sequence[int] = (1, 2, 4, 8),
    client: Any = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Field accuracy and prompt length per selection strategy and ``m``."""
    from credit_risk.llm.evaluation import evaluate_extraction

    client = client or MockLLM(pattern_learning_responder, "pattern-learner")
    selector = DemoSelector(pool, seed=seed)
    runs = [("zero-shot", 0)] + [
        (strategy, m) for strategy in ("random", "nearest") for m in shots
    ]
    rows = []
    for strategy, m in runs:
        blocks = [render_examples(selector.select(t, strategy, m)) for t in texts]
        table, summary = evaluate_extraction(
            client, list(texts), list(gold), examples=blocks
        )
        usage = summary["usage"]
        row = {
            "strategy": strategy,
            "shots": m,
            "field accuracy": summary["field_accuracy"],
            "hallucination rate": summary["hallucination_rate"],
            "exact applications": summary["exact_application_rate"],
            "prompt tokens": usage["prompt_tokens"] / max(usage["calls"], 1),
            "example tokens": float(
                np.mean([approx_tokens(b) if b else 0 for b in blocks])
            ),
        }
        for _, field in table.iterrows():
            row[f"accuracy {field['field']}"] = field["accuracy"]
        rows.append(row)
    return pd.DataFrame(rows)
