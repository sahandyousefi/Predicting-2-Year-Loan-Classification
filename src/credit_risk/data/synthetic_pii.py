"""Personal data inserted into synthetic applications, with gold spans.

Each application receives, with probability ``rate`` per entity type, one
sentence that states a name, a street address, an email address, a phone
number, a social security number or an account number. A share ``hard_rate``
of the sentences uses a form the redaction rules are not written for (a name
in lower case without a cue, a phone number separated by spaces), so recall
below one is expected and measures a known gap. Decoy sentences with a
capitalized company name, a self-description or a long reference number
contain no personal data and measure false positives. All values are invented:
phone numbers use the 555 exchange, email addresses the reserved
``example.com`` domain and card numbers the 4111 test prefix.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from credit_risk.llm.pii import KINDS, Span

FIRST = ["Jordan", "Maria", "Wei", "Aisha", "Daniel", "Priya", "Lucas", "Fatima"]
LAST = ["Lee", "Gonzalez", "Chen", "Okafor", "Novak", "Sharma", "Silva", "Haddad"]
STREETS = ["Birch", "Maple", "Lakeview", "Harbor", "Mill Creek", "Oak Ridge"]
SUFFIXES = ["Street", "Avenue", "Road", "Lane", "Drive", "Court"]
CITIES = [("Springfield", "IL"), ("Columbus", "OH"), ("Austin", "TX")]

# A template returns the sentence and the (start, end) of the entity in it.
Template = Callable[[np.random.Generator], tuple[str, tuple[int, int]]]


def _wrap(prefix: str, value: str, suffix: str = ".") -> tuple[str, tuple[int, int]]:
    return prefix + value + suffix, (len(prefix), len(prefix) + len(value))


def _name(rng: np.random.Generator) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _digits(rng: np.random.Generator, n: int) -> str:
    return "".join(str(d) for d in rng.integers(0, 10, n))


def _street(rng: np.random.Generator) -> str:
    return f"{rng.integers(1, 9999)} {rng.choice(STREETS)} {rng.choice(SUFFIXES)}"


def _address(rng: np.random.Generator) -> str:
    city, state = CITIES[rng.integers(len(CITIES))]
    return f"{_street(rng)}, {city}, {state} {_digits(rng, 5)}"


def _phone(rng: np.random.Generator, sep: str) -> str:
    area, line = rng.integers(201, 989), _digits(rng, 4)
    if sep == "()":
        return f"({area}) 555-{line}"
    return f"{area}{sep}555{sep}{line}"


EASY: dict[str, list[Template]] = {
    "NAME": [
        lambda r: _wrap("My name is ", _name(r)),
        lambda r: _wrap("Regards, ", _name(r)),
    ],
    "ADDRESS": [
        lambda r: _wrap("I live at ", _address(r)),
        lambda r: _wrap("My mailing address is ", _street(r)),
    ],
    "EMAIL": [
        lambda r: _wrap(
            "You can reach me at ",
            f"{r.choice(FIRST).lower()}.{r.choice(LAST).lower()}@example.com",
        )
    ],
    "PHONE": [
        lambda r: _wrap("My phone number is ", _phone(r, "()")),
        lambda r: _wrap("Call me on ", _phone(r, "-")),
    ],
    "SSN": [
        lambda r: _wrap(
            "My SSN is ", f"{_digits(r, 3)}-{_digits(r, 2)}-{_digits(r, 4)}"
        )
    ],
    "ACCOUNT": [
        lambda r: _wrap("My checking account number is ", _digits(r, 10)),
        lambda r: _wrap(
            "My card is ", "4111 " + " ".join(_digits(r, 4) for _ in range(3))
        ),
    ],
}

HARD: dict[str, list[Template]] = {
    "NAME": [lambda r: _wrap("", _name(r).lower(), " here, applying online.")],
    "ADDRESS": [
        lambda r: _wrap(
            "My home is ",
            f"{r.integers(1, 9999)} {str(r.choice(STREETS)).lower()} st",
            " in town.",
        )
    ],
    "EMAIL": [
        lambda r: _wrap(
            "Email ",
            f"{r.choice(FIRST).lower()} at example dot com",
        )
    ],
    "PHONE": [lambda r: _wrap("Text me at ", _phone(r, " "))],
    "SSN": [
        lambda r: _wrap(
            "Social security ", f"{_digits(r, 3)} {_digits(r, 2)} {_digits(r, 4)}"
        )
    ],
    "ACCOUNT": [
        lambda r: _wrap(
            "My member ID at the credit union is ",
            f"A{_digits(r, 1)}-{_digits(r, 2)}-{_digits(r, 4)}",
        )
    ],
}


COMPANIES = ["Harbor Freight Logistics", "Oak Ridge Dental", "Lakeview Medical"]
DECOYS: list[Callable[[np.random.Generator], str]] = [
    lambda r: f"My employer is {r.choice(COMPANIES)}.",
    lambda r: "I am Self Employed as a contractor.",
    lambda r: f"The dealer quote number is {_digits(r, 8)}.",
    lambda r: f"I moved here in {r.integers(1995, 2024)}.",
]


@dataclass
class PiiSample:
    texts: list[str]
    spans: list[list[Span]]
    hard: list[list[bool]]


def add_personal_data(
    texts: list[str],
    rate: float = 0.5,
    hard_rate: float = 0.2,
    decoy_rate: float = 0.3,
    seed: int = 0,
) -> PiiSample:
    """Insert personal data sentences at random sentence boundaries.

    Parameters
    ----------
    texts : list of str
        Applications, for example from ``make_applications``.
    rate : float
        Probability that an application states each entity type.
    hard_rate : float
        Probability that a stated entity uses a form outside the rules.
    decoy_rate : float
        Probability that an application contains one decoy sentence.
    seed : int
        Random seed.
    """
    rng = np.random.default_rng([seed, 406])
    out_texts, out_spans, out_hard = [], [], []
    for text in texts:
        sentences = [s for s in text.split(". ") if s]
        sentences = [s if s.endswith(".") else s + "." for s in sentences]
        inserts: list[tuple[str, tuple[int, int], str, bool]] = []
        for kind in KINDS:
            if rng.uniform() >= rate:
                continue
            hard = bool(rng.uniform() < hard_rate)
            options = (HARD if hard else EASY)[kind]
            sentence, span = options[rng.integers(len(options))](rng)
            inserts.append((sentence, span, kind, hard))
        if rng.uniform() < decoy_rate:
            decoy = DECOYS[rng.integers(len(DECOYS))](rng)
            sentences.insert(int(rng.integers(0, len(sentences) + 1)), decoy)
        slots = rng.integers(0, len(sentences) + 1, len(inserts))
        merged: list[tuple[str, tuple[int, int] | None, str, bool]] = [
            (s, None, "", False) for s in sentences
        ]
        for slot, item in sorted(zip(slots, inserts), key=lambda x: -x[0]):
            merged.insert(int(slot), item)
        pieces: list[str] = []
        spans: list[Span] = []
        hards: list[bool] = []
        pos = 0
        for sentence, where, kind, hard in merged:
            if pieces:
                pos += 1
            if where is not None:
                spans.append(Span(pos + where[0], pos + where[1], kind))
                hards.append(hard)
            pieces.append(sentence)
            pos += len(sentence)
        out_texts.append(" ".join(pieces))
        out_spans.append(spans)
        out_hard.append(hards)
    return PiiSample(out_texts, out_spans, out_hard)
