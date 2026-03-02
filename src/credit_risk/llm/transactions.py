"""Categories of bank transactions and the disposable income they imply.

An affordability check needs income, committed spending and what remains. Each
transaction is assigned to a category, and for an applicant

    disposable income = income - committed spending,

with discretionary spending and transfers between own accounts left out. A
transaction that no method can place is ``unknown`` and is treated with
caution: an unknown debit counts as committed and an unknown credit not as
income.

The model receives transactions in batches and must return every id once. A
category that contradicts the direction of the payment, such as salary for a
debit, is replaced by ``unknown``, as is everything in a batch whose reply
stays invalid. The baseline is a logistic regression on character n-grams.

Methods are compared on the transactions and on the result. The two can
differ: rent is one transaction of some thirty and a third of the spending,
so accuracy by count says little about the error in disposable income.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline, make_pipeline

from credit_risk.data.synthetic_transactions import (
    CATEGORIES,
    COMMITTED,
    INCOME,
    make_statements,
)
from credit_risk.llm.client import BudgetExceeded, LLMClient, MockLLM
from credit_risk.llm.prompts import load_prompt
from credit_risk.llm.structured import complete_structured
from credit_risk.models.linear import logistic_regression

UNKNOWN = "unknown"
DESCRIPTIONS = {
    "salary": "wages or salary from an employer",
    "other_income": "benefits, pension, support payments, refunds",
    "housing": "rent or mortgage",
    "utilities": "electricity, gas, water, waste, internet, phone",
    "groceries": "food and household goods from a supermarket or grocer",
    "transport": "fuel, public transport, taxi, parking",
    "insurance": "insurance premiums",
    "debt_payment": "payments on loans and credit cards",
    "discretionary": "restaurants, leisure, shopping, subscriptions",
    "own_transfer": "transfers between accounts of the same person",
}

# Keyword rules of the offline responder, checked in this order.
KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("salary", ("PAYROLL", "SALARY", "WAGES")),
    ("other_income", ("BENEFIT", "CHILD SUPPORT", "PENSION", "REFUND", "ALIMONY")),
    ("insurance", ("INSURANCE", " INS", "ASSURANCE")),
    ("housing", ("RENT", "MORTGAGE", "LEASING")),
    ("debt_payment", ("LOAN", "CARD PAYMENT", "CARD PMT", "INSTALLMENT")),
    ("utilities", ("ELECTRIC", "WATER", "INTERNET", "GAS CO", "POWER", "BROADBAND")),
    ("transport", ("TRANSIT", "FUEL", "GAS STATION", "PARKING", "TAXI", "TICKET")),
    ("groceries", ("MARKET", "FOODS", "GROCERY")),
    ("own_transfer", ("TRANSFER", "MY SAVINGS")),
    ("discretionary", ("CAFE", "CINEMA", "GYM", "BOOKS", "TAVERN", "SUBSCRIPTION")),
)
_LINE = re.compile(r"^(T\d+) \| (-?[\d.]+) \| (.*)$", re.M)


def category_list() -> str:
    return "\n".join(f"- {c}: {DESCRIPTIONS[c]}" for c in CATEGORIES)


def allowed(category: str, amount: float) -> bool:
    """Whether a category fits the direction of the payment."""
    if category == "own_transfer":
        return True
    return (category in INCOME) == (amount > 0)


def keyword_category(description: str) -> str:
    for category, words in KEYWORDS:
        if any(w in description for w in words):
            return category
    return UNKNOWN


def keyword_responder(system: str, user: str) -> str:
    """``MockLLM`` responder that answers with the keyword rules."""
    items = [
        {"id": m.group(1), "category": keyword_category(m.group(3))}
        for m in _LINE.finditer(user)
    ]
    return json.dumps({"items": items})


def format_transactions(amounts: Sequence[float], texts: Sequence[str]) -> str:
    """Numbered lines for the prompt; line breaks and bars are removed."""
    clean = [re.sub(r"[\s|\"]+", " ", t).strip() for t in texts]
    return "\n".join(
        f"T{i + 1:02d} | {a:.2f} | {t}" for i, (a, t) in enumerate(zip(amounts, clean))
    )


def categorize(
    amounts: Sequence[float],
    texts: Sequence[str],
    client: LLMClient,
    batch: int = 25,
    version: int | None = None,
    max_repairs: int = 1,
) -> list[str]:
    """Categories assigned by the model, ``unknown`` where a check fails."""
    if batch < 1:
        raise ValueError("batch must be positive")
    prompt = load_prompt("transaction_categories", version)
    out: list[str] = []
    for start in range(0, len(texts), batch):
        a, t = amounts[start : start + batch], texts[start : start + batch]
        system, user = prompt.render(
            categories=category_list(), transactions=format_transactions(a, t)
        )
        found: dict[str, str] = {}
        try:
            result = complete_structured(
                client,
                system,
                user,
                "transaction_categories",
                max_repairs=max_repairs,
                max_tokens=64 + 24 * len(t),
            )
        except BudgetExceeded:
            result = None
        if result is not None and result.valid and result.value is not None:
            ids = [item["id"] for item in result.value["items"]]
            # An id that is answered twice has no single answer.
            found = {
                item["id"]: item["category"]
                for item in result.value["items"]
                if ids.count(item["id"]) == 1
            }
        for i, amount in enumerate(a):
            category = found.get(f"T{i + 1:02d}", UNKNOWN)
            known = category in CATEGORIES and allowed(category, amount)
            out.append(category if known else UNKNOWN)
    return out


def _with_direction(texts: Sequence[str], amounts: Sequence[float]) -> list[str]:
    # Reference numbers carry no information and would be memorized.
    return [
        f"{'CREDIT' if a > 0 else 'DEBIT'} {re.sub(r'[0-9]+', '', t)}"
        for t, a in zip(texts, amounts)
    ]


@dataclass
class TfidfCategorizer:
    """Logistic regression on character n-grams of the description.

    Categories that do not fit the direction of the payment are excluded, and
    a transaction is ``unknown`` if no other reaches ``min_proba``.
    """

    min_proba: float = 0.0
    C: float = 10.0
    model: Pipeline | None = None

    def fit(
        self, amounts: Sequence[float], texts: Sequence[str], labels: Sequence[str]
    ) -> TfidfCategorizer:
        self.model = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2),
            logistic_regression(C=self.C, max_iter=1000),
        ).fit(_with_direction(texts, amounts), list(labels))
        return self

    def predict(self, amounts: Sequence[float], texts: Sequence[str]) -> list[str]:
        if self.model is None:
            raise ValueError("fit the categorizer first")
        proba = self.model.predict_proba(_with_direction(texts, amounts))
        classes = self.model.classes_
        mask = np.array([[allowed(c, a) for c in classes] for a in amounts])
        proba = np.where(mask, proba, 0.0)
        best = proba.argmax(axis=1)
        sure = proba[np.arange(len(best)), best] >= self.min_proba
        return [str(classes[b]) if s else UNKNOWN for b, s in zip(best, sure)]


def affordability(
    applicant: Sequence[int],
    amounts: Sequence[float],
    categories: Sequence[str] | np.ndarray,
) -> pd.DataFrame:
    """Income, committed spending and disposable income by applicant."""
    frame = pd.DataFrame(
        {"applicant": applicant, "amount": amounts, "category": categories}
    )
    is_income = frame["category"].isin(INCOME)
    is_committed = frame["category"].isin(COMMITTED) | (
        (frame["category"] == UNKNOWN) & (frame["amount"] < 0)
    )
    frame["income"] = frame["amount"].where(is_income, 0.0)
    frame["committed"] = -frame["amount"].where(is_committed, 0.0)
    out = frame.groupby("applicant")[["income", "committed"]].sum()
    out["disposable"] = out["income"] - out["committed"]
    return out


def score_categories(
    table: pd.DataFrame, predicted: Sequence[str], installment: float = 0.15
) -> dict[str, float]:
    """Accuracy by count and amount, and the error in disposable income.

    A loan is affordable if its installment, a share of true income, does not
    exceed disposable income. ``wrongly_passed`` is the share of unaffordable
    loans that pass on the predicted categories and ``wrongly_failed`` the
    share of affordable ones that fail.
    """
    truth = table["category"].to_numpy()
    pred = np.asarray(predicted, dtype=object)
    size = table["amount"].abs().to_numpy()
    right = pred == truth
    actual = affordability(table["applicant"], table["amount"], truth)
    estimate = affordability(table["applicant"], table["amount"], pred)
    error = (estimate["disposable"] - actual["disposable"]) / actual["income"]
    need = installment * actual["income"]
    passes, should = estimate["disposable"] >= need, actual["disposable"] >= need
    return {
        "accuracy": float(right.mean()),
        "accuracy_amount": float(np.average(right, weights=size)),
        "macro_f1": float(
            f1_score(
                truth, pred, labels=list(CATEGORIES), average="macro", zero_division=0
            )
        ),
        "unknown": float((pred == UNKNOWN).mean()),
        "mean_error": float(error.mean()),
        "mean_abs_error": float(error.abs().mean()),
        "wrongly_passed": float(passes[~should].mean())
        if (~should).any()
        else float("nan"),
        "wrongly_failed": float((~passes)[should].mean())
        if should.any()
        else float("nan"),
    }


def transaction_study(
    client: LLMClient | None = None,
    n_train: int = 200,
    n_test: int = 500,
    opaque_rate: float = 0.1,
    min_proba: float = 0.6,
    installment: float = 0.15,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare methods on statements with known and with new merchants.

    The baseline is fitted on statements with the known merchants and applied
    with and without the option to answer ``unknown``. Without a client, the
    keyword rules stand in for the model.
    """
    client = client or MockLLM(keyword_responder, model="keyword-rules")
    train = make_statements(n_train, opaque_rate, seed=seed).table
    fitted = {
        p: TfidfCategorizer(min_proba=p).fit(
            train["amount"], train["description"], train["category"]
        )
        for p in (0.0, min_proba)
    }
    methods: dict[str, Callable[[list[float], list[str]], list[str]]] = {
        f"llm ({client.model})": lambda a, t: categorize(a, t, client),
        "tfidf, always answers": fitted[0.0].predict,
        f"tfidf, unknown below {min_proba:g}": fitted[min_proba].predict,
    }
    rows = []
    for merchants, new in (("known", False), ("new", True)):
        test = make_statements(n_test, opaque_rate, new, seed=seed + 1).table
        amounts, texts = list(test["amount"]), list(test["description"])
        for name, method in methods.items():
            scores = score_categories(test, method(amounts, texts), installment)
            rows.append({"merchants": merchants, "method": name, **scores})
    return pd.DataFrame(rows)
