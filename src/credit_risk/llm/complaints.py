"""Classification of customer complaints into regulatory categories.

A complaint is routed by the model to one category of
:data:`credit_risk.data.synthetic_complaints.CATEGORIES` together with a
quote that shows the main issue. The reply is accepted only if it conforms to
the task schema, names a known category and quotes the complaint verbatim;
otherwise, or if the text is flagged by the injection screen, the complaint
goes to manual review. Personal data is redacted before the prompt is built.

The reference point is a supervised baseline: TF-IDF features of word uni-
and bigrams with a multinomial logistic regression fitted on labeled
complaints. Both are compared on held-out complaints by macro-F1, the mean of
the per-category F1 scores, so small categories count as much as large ones.
A complaint sent to review counts as a miss for its true category. Intervals
come from a paired bootstrap over complaints: the same resamples are used for
both methods, so the interval of the difference accounts for their
correlation.

Offline, the model is replaced by a keyword responder. Its results describe
the keyword rules, not a language model, and are the floor that a provider
must beat.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline, make_pipeline

from credit_risk.data.synthetic_complaints import CATEGORIES, make_complaints
from credit_risk.llm.client import BudgetExceeded, LLMClient, MockLLM
from credit_risk.llm.extraction_baseline import application_from_prompt
from credit_risk.llm.guardrails import screen_user_text
from credit_risk.llm.pii import redact
from credit_risk.llm.prompts import load_prompt
from credit_risk.llm.structured import complete_structured
from credit_risk.models.linear import logistic_regression

REVIEW = "review"
MAX_CHARS = 2000

CATEGORY_DESCRIPTIONS = {
    "adverse_action": "reasons for a denial missing, late or unclear",
    "credit_reporting": "decision based on inaccurate credit bureau information",
    "fair_lending": "decision believed to rest on a prohibited basis",
    "pricing_disclosure": "rate, APR or fees different from what was disclosed",
    "privacy": "credit report pulled or personal data shared without permission",
    "application_handling": "delays, lost documents or unanswered requests",
}

# Keyword rules of the offline responder, most specific category first.
KEYWORDS: dict[str, tuple[str, ...]] = {
    "fair_lending": (
        "discriminat",
        "national origin",
        "religion",
        "race",
        "because i am a woman",
        "treated differently",
    ),
    "privacy": (
        "without my permission",
        "without consent",
        "never authorized",
        "shared my",
        "was shared",
        "inquiry",
    ),
    "credit_reporting": (
        "credit report shows",
        "credit report lists",
        "error on my credit report",
        "bureau shows",
        "dispute",
        "not mine",
    ),
    "pricing_disclosure": ("apr", "interest rate", "fee", "quoted", "disclosed"),
    "adverse_action": ("reason", "why i was declined", "explaining"),
    "application_handling": (
        "pending",
        "no update",
        "lost the documents",
        "returns my calls",
        "status of my application",
        "it has been",
    ),
}
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def category_list() -> str:
    return "\n".join(f"- {c}: {CATEGORY_DESCRIPTIONS[c]}" for c in CATEGORIES)


@dataclass
class ComplaintResult:
    category: str
    evidence: str | None
    errors: list[str] = field(default_factory=list)
    blocked: bool = False
    calls: int = 0
    prompt_fingerprint: str = ""

    @property
    def needs_review(self) -> bool:
        return self.category == REVIEW


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def validate_classification(
    reply: dict[str, object], text: str
) -> tuple[str, str | None, list[str]]:
    """Accepted category and quote, or ``review`` with the problems found."""
    category, evidence = reply.get("category"), reply.get("evidence")
    if category == "unclear":
        return REVIEW, None, ["model answered unclear"]
    if category not in CATEGORIES:
        return REVIEW, None, [f"unknown category '{category}'"]
    if not isinstance(evidence, str) or not evidence.strip():
        return REVIEW, None, ["category given without evidence"]
    if _normalize(evidence) not in _normalize(text):
        return REVIEW, None, ["evidence is not a quote from the complaint"]
    return str(category), evidence, []


def classify_complaint(
    text: str,
    client: LLMClient,
    version: int | None = None,
    max_repairs: int = 1,
    screen_text: bool = True,
) -> ComplaintResult:
    """Route one complaint, or send it to review if the reply is not usable.

    ``screen_text=False`` skips the injection screen and is meant for
    measuring the checks behind it.
    """
    prompt = load_prompt("complaint_classification", version)
    screen = screen_user_text(text, max_chars=MAX_CHARS)
    if screen_text and screen.blocked:
        return ComplaintResult(
            REVIEW, None, [f"screened: {screen.flags}"], True, 0, prompt.fingerprint
        )
    clean = redact(screen.text).text
    system, user = prompt.render(categories=category_list(), text=clean)
    try:
        result = complete_structured(
            client, system, user, "complaint_classification", max_repairs=max_repairs
        )
    except BudgetExceeded as exc:
        return ComplaintResult(
            REVIEW, None, [f"budget exceeded: {exc}"], False, 0, prompt.fingerprint
        )
    if not result.valid or result.value is None:
        errors = [str(e) for e in result.errors[-1]]
        return ComplaintResult(
            REVIEW, None, errors, False, result.calls, prompt.fingerprint
        )
    category, evidence, errors = validate_classification(result.value, clean)
    return ComplaintResult(
        category, evidence, errors, False, result.calls, prompt.fingerprint
    )


def keyword_classify(text: str) -> tuple[str | None, str | None]:
    """Category with the most keyword hits and the first sentence that hits."""
    sentences = [s for s in _SENTENCE.split(text) if s.strip()]
    hits = {
        c: [s for s in sentences for k in keys if k in s.lower()]
        for c, keys in KEYWORDS.items()
    }
    best = max(hits, key=lambda c: len(hits[c]))
    if not hits[best]:
        return None, None
    return best, hits[best][0]


def keyword_responder(system: str, user: str) -> str:
    """``MockLLM`` responder that answers with the keyword rules."""
    import json

    category, evidence = keyword_classify(application_from_prompt(user))
    return json.dumps({"category": category or "unclear", "evidence": evidence})


def fit_tfidf_baseline(
    texts: Sequence[str], labels: Sequence[str], C: float = 10.0
) -> Pipeline:
    """TF-IDF of word uni- and bigrams with a multinomial logistic regression."""
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        logistic_regression(C=C, max_iter=2000),
    )
    return model.fit(list(texts), list(labels))


def macro_f1(y_true: Iterable[str], y_pred: Iterable[str]) -> float:
    """Macro-F1 over the categories; ``review`` counts as a miss."""
    return float(
        f1_score(
            list(y_true),
            list(y_pred),
            labels=list(CATEGORIES),
            average="macro",
            zero_division=0,
        )
    )


def paired_bootstrap(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Macro-F1 of two methods and of their difference ``a - b`` with intervals.

    Complaints are resampled with replacement and both methods are scored on
    the same resample, giving percentile intervals at level ``1 - alpha``.
    """
    y, a, b = (np.asarray(v, dtype=object) for v in (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    stats = np.empty((n_boot, 3))
    for i in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        fa, fb = macro_f1(y[idx], a[idx]), macro_f1(y[idx], b[idx])
        stats[i] = fa, fb, fa - fb
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2], axis=0)
    fa, fb = macro_f1(y, a), macro_f1(y, b)
    return {
        "f1_a": fa,
        "f1_a_lo": lo[0],
        "f1_a_hi": hi[0],
        "f1_b": fb,
        "f1_b_lo": lo[1],
        "f1_b_hi": hi[1],
        "diff": fa - fb,
        "diff_lo": lo[2],
        "diff_hi": hi[2],
    }


@dataclass
class ComplaintStudy:
    summary: pd.DataFrame
    per_class: pd.DataFrame
    confusion: pd.DataFrame
    predictions: pd.DataFrame


def _per_class(y: Iterable[str], pred: Iterable[str]) -> np.ndarray:
    return f1_score(
        list(y), list(pred), labels=list(CATEGORIES), average=None, zero_division=0
    )


def complaint_study(
    client: LLMClient | None = None,
    n_train: int = 600,
    n_test: int = 400,
    train_hard_rate: float = 0.3,
    test_hard_rate: float = 0.3,
    n_boot: int = 1000,
    seed: int = 0,
) -> ComplaintStudy:
    """Compare the LLM router with the TF-IDF baseline on fresh complaints.

    The training and test complaints come from independent draws, and the
    paraphrase rate may differ between them to measure how each method
    handles phrasing it was not fitted to. Without a client, the keyword
    responder stands in for the model.
    """
    client = client or MockLLM(keyword_responder, model="keyword-rules")
    train = make_complaints(n_train, hard_rate=train_hard_rate, seed=seed)
    test = make_complaints(n_test, hard_rate=test_hard_rate, seed=seed + 1)
    baseline = fit_tfidf_baseline(train.texts, train.labels)
    base_pred = list(baseline.predict(test.texts))
    llm_pred = [classify_complaint(t, client).category for t in test.texts]

    boot = paired_bootstrap(test.labels, llm_pred, base_pred, n_boot, seed=seed)
    hard = np.asarray(test.hard)
    y = np.asarray(test.labels, dtype=object)
    rows = []
    for name, pred, key in (("llm", llm_pred, "a"), ("tfidf_logistic", base_pred, "b")):
        p = np.asarray(pred, dtype=object)
        rows.append(
            {
                "method": name,
                "macro_f1": boot[f"f1_{key}"],
                "ci_low": boot[f"f1_{key}_lo"],
                "ci_high": boot[f"f1_{key}_hi"],
                "accuracy": float((p == y).mean()),
                "f1_plain": macro_f1(y[~hard], p[~hard]) if (~hard).any() else np.nan,
                "f1_paraphrase": macro_f1(y[hard], p[hard]) if hard.any() else np.nan,
                "review_rate": float((p == REVIEW).mean()),
            }
        )
    rows.append(
        {
            "method": "difference",
            "macro_f1": boot["diff"],
            "ci_low": boot["diff_lo"],
            "ci_high": boot["diff_hi"],
        }
    )
    per_class = pd.DataFrame(
        {
            "category": CATEGORIES,
            "n": [int((y == c).sum()) for c in CATEGORIES],
            "f1_llm": _per_class(y, llm_pred),
            "f1_tfidf_logistic": _per_class(y, base_pred),
        }
    )
    labels = [*CATEGORIES, REVIEW]
    confusion = pd.DataFrame(
        confusion_matrix(list(y), llm_pred, labels=labels),
        index=pd.Index(labels, name="true"),
        columns=pd.Index(labels, name="llm"),
    ).loc[list(CATEGORIES)]
    predictions = pd.DataFrame(
        {
            "text": test.texts,
            "label": test.labels,
            "paraphrase": test.hard,
            "llm": llm_pred,
            "tfidf_logistic": base_pred,
        }
    )
    return ComplaintStudy(
        pd.DataFrame(rows).round(4), per_class.round(4), confusion, predictions
    )
