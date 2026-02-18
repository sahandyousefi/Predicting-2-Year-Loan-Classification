"""Selective field extraction with confidence from agreement.

Each application is extracted ``K`` times with different prompt versions (or
different clients). For every field the consensus is the most frequent
accepted value and its confidence is the share of the ``K`` runs that return
it, so a field that one run leaves empty or reads differently has confidence
below one. A field is used only when its confidence reaches a threshold;
otherwise the extractor abstains and the field goes to review.

Agreement detects errors that vary between runs. An error that every run
makes, such as a phrasing none of the prompts handles, is invisible to it, so
the accuracy of fields with full agreement is measured, not assumed.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from credit_risk.llm.client import LLMClient
from credit_risk.llm.extraction import FIELDS, FieldSpec, extract_fields
from credit_risk.llm.extraction_baseline import (
    application_from_prompt,
    rule_based_extract,
)

Run = tuple[LLMClient, int | None]


@dataclass
class FieldVote:
    value: Any
    confidence: float
    votes: tuple[Any, ...]


def _key(value: Any) -> Any:
    return round(float(value), 4) if isinstance(value, (int, float)) else value


def consensus(values: Sequence[Any]) -> FieldVote:
    """Most frequent non-null value and the share of runs that return it.

    Ties are broken by the order of the runs.
    """
    accepted = [v for v in values if v is not None]
    if not accepted:
        return FieldVote(None, 0.0, tuple(values))
    counts = Counter(_key(v) for v in accepted)
    best = max(counts.values())
    value = next(v for v in accepted if counts[_key(v)] == best)
    return FieldVote(value, best / len(values), tuple(values))


def extract_with_agreement(
    text: str, runs: Sequence[Run], fields: tuple[FieldSpec, ...] = FIELDS
) -> dict[str, FieldVote]:
    """Extract ``text`` once per run and vote field by field."""
    results = [extract_fields(text, client, fields, version=v) for client, v in runs]
    return {
        spec.name: consensus([r.values.get(spec.name) for r in results])
        for spec in fields
    }


def _matches(spec: FieldSpec, predicted: Any, truth: Any) -> bool:
    if spec.kind == "category":
        return bool(predicted == truth)
    tol = {"amount": 0.5, "percent": 5e-3}.get(spec.kind, 1e-9)
    return abs(float(predicted) - float(truth)) <= tol


def vote_table(
    votes: Sequence[dict[str, FieldVote]],
    gold: Sequence[dict[str, Any]],
    fields: tuple[FieldSpec, ...] = FIELDS,
) -> pd.DataFrame:
    """One row per application and field with confidence and correctness."""
    rows = []
    for i, (vote, truth) in enumerate(zip(votes, gold)):
        for spec in fields:
            v, t = vote[spec.name], truth.get(spec.name)
            rows.append(
                {
                    "application": i,
                    "field": spec.name,
                    "stated": t is not None,
                    "answered": v.value is not None,
                    "confidence": v.confidence,
                    "correct": (
                        v.value is not None
                        and t is not None
                        and _matches(spec, v.value, t)
                    ),
                }
            )
    return pd.DataFrame(rows)


def coverage_accuracy(table: pd.DataFrame) -> pd.DataFrame:
    """Coverage and selective accuracy at each attainable threshold.

    Over stated fields, coverage is the share answered with confidence at
    least the threshold and accuracy the share of those that are correct.
    Over unstated fields, the hallucination rate is the share answered.
    """
    stated, unstated = table[table["stated"]], table[~table["stated"]]
    levels = sorted(set(table.loc[table["answered"], "confidence"]))
    rows = []
    for tau in levels:
        kept = stated["answered"] & (stated["confidence"] >= tau)
        n = int(kept.sum())
        halluc = unstated["answered"] & (unstated["confidence"] >= tau)
        rows.append(
            {
                "threshold": tau,
                "coverage": n / len(stated) if len(stated) else np.nan,
                "accuracy": stated.loc[kept, "correct"].mean() if n else np.nan,
                "answered": n,
                "errors": int((kept & ~stated["correct"]).sum()),
                "hallucination": halluc.mean() if len(unstated) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def accuracy_lower_bound(correct: int, n: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson lower confidence bound for a proportion."""
    if n == 0:
        return 0.0
    if correct == 0:
        return 0.0
    return float(stats.beta.ppf(alpha, correct, n - correct + 1))


def choose_threshold(
    table: pd.DataFrame, target: float = 0.99, alpha: float = 0.05
) -> tuple[float | None, float]:
    """Lowest threshold whose accuracy is at least ``target`` with confidence.

    The accuracy of answered stated fields must have a one-sided
    ``1 - alpha`` Clopper-Pearson lower bound of at least ``target``, which
    guards against a threshold chosen on a handful of lucky answers. Returns
    the threshold, or ``None`` if no threshold qualifies, and its coverage.
    """
    stated = table[table["stated"]]
    for tau in sorted(set(table.loc[table["answered"], "confidence"])):
        kept = stated["answered"] & (stated["confidence"] >= tau)
        n, k = int(kept.sum()), int(stated.loc[kept, "correct"].sum())
        if n and accuracy_lower_bound(k, n, alpha) >= target:
            return tau, n / len(stated)
    return None, 0.0


def evaluate_threshold(table: pd.DataFrame, tau: float | None) -> dict[str, float]:
    """Coverage, accuracy and hallucination rate at a fixed threshold."""
    stated, unstated = table[table["stated"]], table[~table["stated"]]
    if tau is None:
        return {"coverage": 0.0, "accuracy": float("nan"), "hallucination": 0.0}
    kept = stated["answered"] & (stated["confidence"] >= tau)
    return {
        "coverage": float(kept.mean()),
        "accuracy": float(stated.loc[kept, "correct"].mean()) if kept.any() else 0.0,
        "hallucination": float(
            (unstated["answered"] & (unstated["confidence"] >= tau)).mean()
        ),
    }


def selective_study(
    runs: Sequence[Run],
    texts: Sequence[str],
    gold: Sequence[dict[str, Any]],
    target: float = 0.99,
    alpha: float = 0.05,
    calibration_share: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Choose a threshold on a calibration split and apply it to the rest.

    Returns the coverage-accuracy table of the evaluation split and a summary
    with the chosen threshold, its calibration coverage and the coverage,
    accuracy and hallucination rate it gives on the evaluation split.
    """
    votes = [extract_with_agreement(t, runs) for t in texts]
    table = vote_table(votes, gold)
    n_cal = int(round(calibration_share * len(texts)))
    cal = table[table["application"] < n_cal]
    test = table[table["application"] >= n_cal]
    tau, cal_coverage = choose_threshold(cal, target, alpha)
    summary: dict[str, Any] = {
        "runs": len(runs),
        "threshold": tau,
        "calibration coverage": cal_coverage,
    }
    summary.update({f"test {k}": v for k, v in evaluate_threshold(test, tau).items()})
    return coverage_accuracy(test), summary


def noisy_rule_responder(error_rate: float, seed: int = 0) -> Callable[[str, str], str]:
    """Rule-based responder with independent errors per prompt.

    With probability ``error_rate`` each extracted field is dropped or, for
    counts, replaced by another count and its quote from the same text, an
    error that passes the quote check. The random stream depends on the
    system prompt, so two prompt versions err independently on the same
    application. This simulates run-to-run variation offline; it is not a
    model of any provider.
    """
    counts = [f.name for f in FIELDS if f.kind == "int"]

    def respond(system: str, user: str) -> str:
        digest = hashlib.sha256(f"{seed}|{system}|{user}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        out = rule_based_extract(application_from_prompt(user))
        fields = out["fields"]
        original = {k: dict(v) for k, v in fields.items()}
        for name, item in fields.items():
            if item["value"] is None or rng.uniform() >= error_rate:
                continue
            others = [
                k
                for k in counts
                if k != name
                and original[k]["value"] is not None
                and original[k]["value"] != item["value"]
            ]
            if name in counts and others and rng.uniform() < 0.5:
                fields[name] = dict(original[str(rng.choice(others))])
            else:
                fields[name] = {"value": None, "evidence": None}
        return json.dumps(out)

    return respond
