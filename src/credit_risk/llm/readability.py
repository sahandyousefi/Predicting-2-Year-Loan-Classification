"""Readability of adverse action notices in English and Spanish.

A notice can cite the right reasons in a form that the applicant cannot
follow. The checks here sit next to the grounding checks of
:mod:`credit_risk.llm.notices` and look at wording only:

* a grade-level formula over the whole notice, Flesch-Kincaid for English
  (Kincaid et al., 1975) and the Szigriszt-Pazos index for Spanish
  (Szigriszt Pazos, 1993; Barrio-Cantalejo et al., 2008);
* the length of the longest sentence, which an average can hide;
* terms of credit modeling that a reader cannot be expected to know.

The formulas use only the lengths of words and sentences. They do not measure
whether the text is true or complete, and the shortest way to a good value is
to say less. Readability is therefore a second condition for a notice that has
passed the grounding checks and never replaces them.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import pandas as pd

from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.client import LLMClient

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?|\d+(?:[.,]\d+)*")
_SENTENCE = re.compile(r"(?<=[.!?:;])\s+")

# Words whose vowel letters mislead the rules below.
_SYLLABLES_EN = {
    "being": 2,
    "business": 2,
    "area": 3,
    "every": 2,
    "household": 2,
    "idea": 3,
    "people": 2,
    "science": 2,
    "something": 2,
    "sometimes": 2,
    "therefore": 2,
}


def syllables_en(word: str) -> int:
    """Number of syllables of an English word by spelling rules."""
    w = re.sub(r"[^a-z]", "", word.lower().replace("’s", "").replace("'s", ""))
    if not w:
        # A number is read as one unit, like a short word.
        return 1
    if w in _SYLLABLES_EN:
        return _SYLLABLES_EN[w]
    count = len(re.findall(r"[aeiouy]+", w))
    # Silent endings: "late", "missed", "lines"; not "table" or "limited".
    if (
        re.search(r"[^aeiouy]e$", w)
        and not re.search(r"[^aeiouylr]le$", w)
        or re.search(r"[^aeiouytd]ed$", w)
        or re.search(r"[^aeiouyscxzg]es$", w)
        and not re.search(r"(?:sh|ch|[^aeiouylr]l)es$", w)
    ):
        count -= 1
    # The silent e of a stem stays silent before these endings: "statement".
    count -= bool(re.search(r"[aeiouy][^aeiouy]+e(?:ly|ments?|ful|less)$", w))
    # Neighbouring vowels in separate syllables: "period", "evaluate", "going",
    # but not after c, s or t, as in "social" or "precious".
    count += len(re.findall(r"(?<![csgtx])i(?:a(?!g)|o|um|et)|[ct]iat", w))
    count += len(re.findall(r"[^q]ua[lt]|eo(?!us)|[aeou]ing", w))
    return max(count, 1)


def syllables_es(word: str) -> int:
    """Number of syllables of a Spanish word.

    Two strong vowels (a, e, o) or a stressed i or u next to a strong vowel
    form separate syllables; other vowel groups form one.
    """
    w = re.sub(r"[^a-záéíóúüñ]", "", word.lower())
    if not w:
        return 1
    w = re.sub(r"qu(?=[eiéí])", "q", w)
    w = re.sub(r"gu(?=[eiéí])", "g", w)
    w = re.sub(r"y$", "i", w)
    count = 0
    for group in re.findall(r"[aeiouáéíóúü]+", w):
        nuclei = len(re.findall(r"[aeoáéóíú]", group))
        count += max(nuclei, 1)
    return max(count, 1)


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE.split(text.strip()) if _WORD.search(s)]


@dataclass(frozen=True)
class Readability:
    """Counts and scores of a text.

    ``score`` is the Flesch-Kincaid grade for English, where lower is easier,
    and the Szigriszt-Pazos index for Spanish, where higher is easier.
    """

    language: str
    words: int
    sentences: int
    syllables: int
    longest_sentence: int
    score: float


def measure(text: str, language: str = "en") -> Readability:
    """Readability counts and score of a text in ``"en"`` or ``"es"``."""
    counters: dict[str, Callable[[str], int]] = {
        "en": syllables_en,
        "es": syllables_es,
    }
    if language not in counters:
        raise ValueError(f"language must be one of {sorted(counters)}")
    lengths = [len(_WORD.findall(s)) for s in split_sentences(text)]
    if not lengths:
        raise ValueError("the text has no words")
    words = sum(lengths)
    syllables = sum(counters[language](w) for w in _WORD.findall(text))
    per_sentence, per_word = words / len(lengths), syllables / words
    if language == "en":
        score = 0.39 * per_sentence + 11.8 * per_word - 15.59
    else:
        score = 206.835 - 62.3 * per_word - per_sentence
    return Readability(
        language, words, len(lengths), syllables, max(lengths), float(score)
    )


@dataclass(frozen=True)
class ReadabilityLimits:
    """Limits that a notice must keep.

    ``min_index`` of 55 is the lower end of "normal" difficulty on the INFLESZ
    scale for Spanish.
    """

    max_grade: float = 8.0
    min_index: float = 55.0
    max_sentence_words: int = 25


# Terms of the model or of the trade, not of the applicant.
JARGON = {
    "en": re.compile(
        r"\b(model\w*|algorithm\w*|score cut-?off|probabilit\w*|log-odds|"
        r"coefficient\w*|utili[sz]ation|delinquen\w*|revolving|derogatory|"
        r"obligor\w*|proportion|ratio|tradelines?|adverse action)\b",
        re.I,
    ),
    "es": re.compile(
        r"\b(modelos?|algoritmos?|probabilidad\w*|coeficientes?|morosidad|"
        r"rotativ\w*|proporci[oó]n|ratio|acci[oó]n adversa)\b",
        re.I,
    ),
}

# Fixed wording in plain language. Each text keeps a topic term of its code,
# so it passes the same grounding checks as a drafted statement.
PLAIN_TEXT = {
    "en": {
        "DELINQ": "You have paid some bills late",
        "UTIL": "Your card balances are too close to your credit limits",
        "DEBT": "Your debt payments are too high for your income",
        "INCOME": "Your income is too low for this amount of credit",
        "EXPOSURE": "You have too many open credit accounts for your income",
        "HISTORY": "Your credit history is too short",
        "HOUSEHOLD": "Your household costs are too high for your income",
    },
    "es": {
        "DELINQ": "Ha hecho algunos pagos con atraso",
        "UTIL": "Los saldos de sus tarjetas están muy cerca del límite",
        "DEBT": "Paga demasiado cada mes por sus deudas para lo que gana",
        "INCOME": "Sus ingresos son bajos para este monto de crédito",
        "EXPOSURE": "Tiene muchas cuentas de crédito abiertas para lo que gana",
        "HISTORY": "Su historial de crédito es muy corto",
        "HOUSEHOLD": "Los gastos de su hogar son altos para lo que gana",
    },
}
_PLAIN_FRAME = {
    "en": (
        "We cannot approve your request at this time.",
        "You can write to us within 60 days to ask for the reasons.",
    ),
    "es": (
        "No podemos aprobar su solicitud en este momento.",
        "Puede pedir los motivos por escrito. Tiene 60 días desde este aviso.",
    ),
}


def plain_notice(reasons: Iterable[ReasonCode], language: str = "en") -> dict[str, Any]:
    """Notice from the plain-language texts of the reason codes."""
    texts = PLAIN_TEXT[language]
    summary, next_steps = _PLAIN_FRAME[language]
    return {
        "summary": summary,
        "reasons": [
            {"code": r.code, "statement": texts.get(r.code, r.description) + "."}
            for r in reasons
        ],
        "next_steps": next_steps,
    }


def notice_text(notice: dict[str, Any]) -> str:
    """Text of a notice in reading order, one sentence at least per part."""
    parts = [
        str(notice["summary"]),
        *(str(r["statement"]) for r in notice["reasons"]),
        str(notice["next_steps"]),
    ]
    return " ".join(p if re.search(r"[.!?]\s*$", p) else p + "." for p in parts)


def readability_errors(
    notice: dict[str, Any],
    limits: ReadabilityLimits | None = None,
    language: str = "en",
) -> list[str]:
    """Violations of the limits by a notice that has the required keys."""
    limits = limits or ReadabilityLimits()
    text = notice_text(notice)
    result = measure(text, language)
    errors = []
    if language == "en" and result.score > limits.max_grade:
        errors.append(f"grade level {result.score:.1f} above {limits.max_grade:g}")
    if language == "es" and result.score < limits.min_index:
        errors.append(f"reading index {result.score:.0f} below {limits.min_index:g}")
    if result.longest_sentence > limits.max_sentence_words:
        errors.append(
            f"sentence of {result.longest_sentence} words, "
            f"limit {limits.max_sentence_words}"
        )
    terms = sorted({m.group(0).lower() for m in JARGON[language].finditer(text)})
    if terms:
        errors.append(f"technical terms: {terms}")
    return errors


def reason_combinations(max_reasons: int = 4) -> list[list[ReasonCode]]:
    """Every set of one to ``max_reasons`` reason codes."""
    return [
        [ReasonCode(c, REASON_TEXT[c], 1.0) for c in codes]
        for k in range(1, max_reasons + 1)
        for codes in combinations(REASON_TEXT, k)
    ]


def evaluate_drafts(
    client: LLMClient,
    version: int | None = None,
    limits: ReadabilityLimits | None = None,
) -> dict[str, float]:
    """Drafted notices on the fixed case set with and without the limits.

    ``grounded`` is the share of cases whose draft passes the grounding
    checks, ``readable`` the share that also keeps the limits and is sent as
    drafted. ``grade_drafted`` covers the grounded drafts and ``grade_sent``
    all notices after replacement by the plain wording.
    """
    from credit_risk.llm.evaluation import load_notice_cases
    from credit_risk.llm.notices import generate_notice

    limits = limits or ReadabilityLimits()
    cases = load_notice_cases()
    free = [generate_notice(c, client, version=version) for c in cases]
    sent = [generate_notice(c, client, version=version, limits=limits) for c in cases]
    grades = [measure(notice_text(r.notice)).score for r in free if r.valid]
    return {
        "grounded": sum(r.valid for r in free) / len(cases),
        "readable": sum(r.valid for r in sent) / len(cases),
        "grade_drafted": sum(grades) / len(grades) if grades else float("nan"),
        "grade_sent": sum(measure(notice_text(r.notice)).score for r in sent)
        / len(cases),
    }


def wording_table(limits: ReadabilityLimits | None = None) -> pd.DataFrame:
    """Standard and plain wording over all combinations of reason codes.

    ``grounded`` is the share of notices that pass the lexical checks of the
    language, ``readable`` the share that keeps every limit.
    """
    from credit_risk.llm.notices import template_notice, validate_notice
    from credit_risk.llm.translation import spanish_errors, template_notice_es

    versions: list[tuple[str, str, Callable[[list[ReasonCode]], dict[str, Any]]]] = [
        ("en", "standard", template_notice),
        ("en", "plain", lambda r: plain_notice(r, "en")),
        ("es", "standard", template_notice_es),
        ("es", "plain", lambda r: plain_notice(r, "es")),
    ]
    rows = []
    for language, wording, build in versions:
        for reasons in reason_combinations():
            notice = build(reasons)
            if language == "en":
                grounding = validate_notice(notice, reasons)
            else:
                source = plain_notice(reasons) if wording == "plain" else None
                grounding = spanish_errors(
                    notice, reasons, source or template_notice(reasons)
                )
            result = measure(notice_text(notice), language)
            rows.append(
                {
                    "language": language,
                    "wording": wording,
                    "score": result.score,
                    "longest_sentence": result.longest_sentence,
                    "grounded": not grounding,
                    "readable": not readability_errors(notice, limits, language),
                }
            )
    grouped = pd.DataFrame(rows).groupby(["language", "wording"], sort=False)
    return grouped.agg(
        notices=("score", "size"),
        mean_score=("score", "mean"),
        min_score=("score", "min"),
        max_score=("score", "max"),
        longest_sentence=("longest_sentence", "max"),
        grounded=("grounded", "mean"),
        readable=("readable", "mean"),
    ).reset_index()
