"""Synthetic free-text loan applications with known field values.

Each application is a short first-person statement built from the benchmark
attributes of one synthetic borrower, a loan purpose and a few distracting
facts (job tenure, rent, requested amount). Every field is stated with one of
several phrasings, some of which the rule-based baseline is not written for,
and each field is left out with probability ``missing_rate``. The gold record
holds the stated value of each field, or ``None`` when it was left out. These
texts measure extraction on a known distribution; they are not a sample of
real applications.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.data.synthetic_text import PURPOSES, TEMPLATES

_APPLICATION_STREAM = 404
_MISSTATEMENT_STREAM = 405
MISSTATEMENTS = (
    "income_overstated",
    "debt_understated",
    "utilization_understated",
    "delinquency_understated",
)
WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight"]

Phrase = Callable[[np.random.Generator, float], str]


def _word(n: float) -> str:
    n = int(n)
    return WORDS[n] if n < len(WORDS) else str(n)


def _count(n: float, singular: str, plural: str) -> str:
    return f"{_word(n)} {singular if int(n) == 1 else plural}"


def _money(rng: np.random.Generator, x: float) -> str:
    style = rng.integers(3)
    if style == 2 and x >= 1000 and x % 100 == 0:
        return f"{x / 1000:.1f}k"
    if style == 1:
        return f"{x:.0f} dollars"
    return f"${x:,.0f}"


def _times(rng: np.random.Generator, n: float) -> str:
    n = int(n)
    if n == 0:
        return "zero times"
    if n == 1:
        return str(rng.choice(["once", "one time"]))
    if n == 2:
        return str(rng.choice(["twice", "two times"]))
    return f"{_word(n)} times"


PHRASES: dict[str, list[Phrase]] = {
    "age": [
        lambda r, v: f"I'm {v:.0f}",
        lambda r, v: f"I am {v:.0f} years old",
        lambda r, v: f"my age is {v:.0f}",
    ],
    "monthly_inc": [
        lambda r, v: f"my take-home pay is about {_money(r, v)} a month",
        lambda r, v: f"I earn {_money(r, v)} per month after tax",
        lambda r, v: f"I bring home around {_money(r, v)} every month",
    ],
    "monthly_debt": [
        lambda r, v: f"I pay {_money(r, v)} a month toward existing loans and cards",
        lambda r, v: f"my debt payments come to {_money(r, v)} per month",
        lambda r, v: f"about {_money(r, v)} of each month goes to what I owe",
    ],
    "dependents": [
        lambda r, v: f"I have {_count(v, 'dependent', 'dependents')}",
        lambda r, v: f"I support {_count(v, 'child', 'children')}",
        lambda r, v: (
            "one person relies on my income"
            if v == 1
            else f"{_word(v)} people rely on my income"
        ),
    ],
    "open_credit": [
        lambda r, v: f"I have {v:.0f} open credit accounts",
        lambda r, v: f"there are {v:.0f} active credit lines in my name",
        lambda r, v: f"my credit report shows {v:.0f} accounts I still use",
    ],
    "real_estate": [
        lambda r, v: f"I have {_count(v, 'mortgage', 'mortgages')}",
        lambda r, v: f"I hold {_count(v, 'real estate loan', 'real estate loans')}",
        lambda r, v: f"I am paying off {_count(v, 'home loan', 'home loans')}",
    ],
    "rev_util": [
        lambda r, v: f"my cards are at about {v * 100:.0f}% of their limits",
        lambda r, v: f"I am using {v * 100:.0f} percent of my revolving credit",
        lambda r, v: f"my balances sit near {v * 100:.0f}% of what I can borrow",
    ],
    "late_30_59": [
        lambda r, v: f"I was 30-59 days late {_times(r, v)}",
        lambda r, v: f"I paid 30 to 59 days past due {_times(r, v)}",
        lambda r, v: f"a bill slipped by a month or so {_times(r, v)}",
    ],
    "late_60_89": [
        lambda r, v: f"I was 60-89 days late {_times(r, v)}",
        lambda r, v: f"I fell 60 to 89 days past due {_times(r, v)}",
        lambda r, v: f"I was two months behind {_times(r, v)}",
    ],
    "late_90": [
        lambda r, v: f"I was 90 or more days late {_times(r, v)}",
        lambda r, v: f"I went 90+ days past due {_times(r, v)}",
        lambda r, v: f"an account was three months behind {_times(r, v)}",
    ],
}

DISTRACTORS: list[Callable[[np.random.Generator], str]] = [
    lambda r: f"I have been with my employer for {r.integers(2, 25)} years",
    lambda r: f"rent on my apartment is ${r.integers(6, 25) * 100:,} a month",
    lambda r: f"I am asking to borrow ${r.integers(2, 40) * 500:,}",
    lambda r: f"my credit score was around {r.integers(560, 800)} last time I checked",
]


@dataclass
class ApplicationSample:
    """Applications, the values they state, and the bureau attributes.

    ``misstated`` holds the type of misstatement injected into each
    application, or ``None`` for an honest one.
    """

    texts: list[str]
    gold: list[dict[str, float | str | None]]
    attributes: pd.DataFrame
    misstated: list[str | None]
    evidence: list[dict[str, str]] = dataclasses.field(default_factory=list)


def _misstate(rng: np.random.Generator, values: dict[str, float]) -> str:
    """Change one stated value in the direction that flatters the applicant."""
    late = ("late_30_59", "late_60_89", "late_90")
    options = ["income_overstated", "debt_understated"]
    if values["rev_util"] >= 0.3:
        options.append("utilization_understated")
    if any(values[k] > 0 for k in late):
        options.append("delinquency_understated")
    kind = str(rng.choice(options))
    if kind == "income_overstated":
        values["monthly_inc"] = values["monthly_inc"] * rng.uniform(1.3, 1.8)
    elif kind == "debt_understated":
        values["monthly_debt"] = round(
            values["monthly_debt"] * rng.uniform(0.3, 0.6), -1
        )
    elif kind == "utilization_understated":
        values["rev_util"] = round(values["rev_util"] * rng.uniform(0.3, 0.6), 2)
    else:
        for k in late:
            values[k] = 0.0
    return kind


def _sentence(clause: str) -> str:
    return clause[0].upper() + clause[1:] + "."


def make_applications(
    n: int = 200,
    missing_rate: float = 0.15,
    hard_rate: float = 0.3,
    seed: int = 0,
    misstatement_rate: float = 0.0,
) -> ApplicationSample:
    """Generate applications and their gold field values.

    Parameters
    ----------
    n : int
        Number of applications.
    missing_rate : float
        Probability that a field is not mentioned.
    hard_rate : float
        Probability that a mentioned field uses the last phrasing in its list,
        which avoids the keywords the rule-based baseline relies on.
    seed : int
        Random seed.
    misstatement_rate : float
        Probability that an applicant misstates one field in their favour:
        income inflated by 30% to 80%, debt payments or utilization reduced
        by 40% to 70%, or past delinquencies denied. The bureau attributes
        keep the true values.
    """
    attrs = make_synthetic(SyntheticSpec(n=n, base_rate=0.2, seed=seed))
    rng = np.random.default_rng([seed, _APPLICATION_STREAM])
    # A separate stream keeps honest applications identical for any rate.
    mis_rng = np.random.default_rng([seed, _MISSTATEMENT_STREAM])
    misstated: list[str | None] = []
    names = list(PURPOSES)
    prior = np.array([PURPOSES[k][0] for k in names])
    texts, gold, evidence = [], [], []
    for _, row in attrs.iterrows():
        record: dict[str, float | str | None] = {}
        quotes: dict[str, str] = {}
        values = {
            "age": float(row["age"]),
            "monthly_inc": float(row["monthly_inc"]),
            "monthly_debt": float(round(row["debt_ratio"] * row["monthly_inc"], -1)),
            "dependents": float(row["dependents"]),
            "open_credit": float(row["open_credit"]),
            "real_estate": float(row["real_estate"]),
            "rev_util": round(float(row["rev_util"]) * 100) / 100,
            "late_30_59": float(row["late_30_59"]),
            "late_60_89": float(row["late_60_89"]),
            "late_90": float(row["late_90"]),
        }
        draw = mis_rng.uniform()
        misstated.append(
            _misstate(mis_rng, values) if draw < misstatement_rate else None
        )
        clauses = []
        late = ("late_30_59", "late_60_89", "late_90")
        never_late = all(values[k] == 0 for k in late) and rng.uniform() < 0.7
        for field, value in values.items():
            if field in late and never_late:
                continue
            if rng.uniform() < missing_rate:
                record[field] = None
                continue
            options = PHRASES[field]
            k = (
                len(options) - 1
                if rng.uniform() < hard_rate
                else rng.integers(len(options) - 1)
            )
            if field == "monthly_inc":
                # Income is rounded as applicants state it; gold follows the text.
                value = float(round(value, -2))
            text = options[k](rng, value)
            record[field] = value
            quotes[field] = _sentence(text)
            clauses.append(text)
        if never_late:
            for col in late:
                record[col] = 0.0
                quotes[col] = _sentence("I have never been late on a payment")
            clauses.append("I have never been late on a payment")
        purpose = names[rng.choice(len(names), p=prior / prior.sum())]
        if rng.uniform() < missing_rate:
            record["purpose"] = None
        else:
            record["purpose"] = purpose
            clauses.append(f"purpose of the loan: {rng.choice(TEMPLATES[purpose])}")
            quotes["purpose"] = _sentence(clauses[-1])
        clauses += [DISTRACTORS[i](rng) for i in rng.permutation(len(DISTRACTORS))[:2]]
        order = rng.permutation(len(clauses))
        texts.append(" ".join(_sentence(clauses[i]) for i in order))
        gold.append(record)
        evidence.append(quotes)
    return ApplicationSample(texts, gold, attrs, misstated, evidence)
