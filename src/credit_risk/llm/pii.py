"""Redaction of personal data from applicant text before it reaches a prompt.

Detection is rule based: regular expressions for structured identifiers
(email, phone, social security, card and account numbers) and cue phrases for
names and street addresses. Each detected span is replaced by a typed
placeholder such as ``[NAME]``. The rules are tuned to keep the figures the
extractor needs: amounts with a currency sign or thousands separator, ages,
percentages and counts are not identifiers.

Rules cannot find a name that appears without a cue or in lower case, so
recall is measured on synthetic applications in
:func:`evaluate_redaction` and reported with the misses, not assumed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KINDS = ("NAME", "ADDRESS", "EMAIL", "PHONE", "SSN", "ACCOUNT")

_NAME_WORD = r"[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?"
_FULL_NAME = rf"{_NAME_WORD}(?:\s+[A-Z]\.)?(?:\s+{_NAME_WORD}){{1,2}}"
_STREET = (
    r"Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct"
    r"|Way|Place|Pl|Terrace|Circle|Parkway"
)

PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "EMAIL": [re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")],
    "SSN": [re.compile(r"\b\d{3}-\d{2}-\d{4}\b")],
    "PHONE": [
        re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?\(\d{3}\)\s?\d{3}[\s.-]\d{4}\b"),
        re.compile(r"(?<![\w$,])(?:\+?1[\s.-])?\d{3}[.-]\d{3}[.-]\d{4}\b"),
    ],
    "ACCOUNT": [
        # Card numbers in groups of four.
        re.compile(r"(?<![\w$,.])\d{4}(?:[ -]\d{4}){3}\b"),
        # Unformatted runs of eight or more digits; amounts carry separators.
        re.compile(r"(?<![\w$,.])\d{8,19}\b(?![.,]\d)"),
        # Shorter numbers introduced as an account, routing or member number.
        re.compile(
            r"(?i:\b(?:account|acct|routing|member|customer|loan)\s*"
            r"(?:number|no\.?|#|id)\s*(?:is\s*)?:?\s*)"
            r"([A-Za-z0-9-]{0,4}\d[\d-]{4,}\d)\b"
        ),
    ],
    "ADDRESS": [
        re.compile(
            rf"\b\d{{1,6}}\s+(?:[NSEW]\.?\s+)?(?:[A-Z][a-z]+\s+){{1,3}}(?:{_STREET})\b\.?"
            r"(?:,?\s+(?:Apt|Unit|Suite)\.?\s*#?\w+)?"
            r"(?:,\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)?"
            r"(?:,\s+[A-Z]{2})?(?:\s+\d{5}(?:-\d{4})?)?"
        ),
        re.compile(r"(?i:\b(?:zip|postal)\s*code\s*(?:is\s*)?:?\s*)(\d{5})\b"),
    ],
    "NAME": [
        re.compile(
            rf"(?i:\b(?:my name is|name:|i am|i'm|this is|signed|regards,|"
            rf"sincerely,|thanks,|applicant:)\s+)({_FULL_NAME})"
        ),
        re.compile(rf"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+({_NAME_WORD}(?:\s+{_NAME_WORD})?)"),
        re.compile(
            rf"(?i:\b(?:my (?:wife|husband|spouse|partner|son|daughter|employer is)|"
            rf"co-signer is|cosigner is)\s+)({_FULL_NAME}|{_NAME_WORD})"
        ),
    ],
}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str


@dataclass
class Redaction:
    """Redacted text and the spans of the original text that were replaced."""

    text: str
    spans: list[Span] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        return {k: sum(s.kind == k for s in self.spans) for k in KINDS}


def detect(text: str, kinds: tuple[str, ...] = KINDS) -> list[Span]:
    """Detected spans, with overlaps resolved in favour of the longer span."""
    found: list[Span] = []
    for kind in kinds:
        for pattern in PATTERNS[kind]:
            for m in pattern.finditer(text):
                start, end = m.span(1) if m.groups() else m.span()
                found.append(Span(start, end, kind))
    found.sort(key=lambda s: (-(s.end - s.start), s.start))
    kept: list[Span] = []
    for span in found:
        if all(span.end <= k.start or span.start >= k.end for k in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: s.start)


def redact(text: str, kinds: tuple[str, ...] = KINDS) -> Redaction:
    """Replace every detected span by ``[KIND]``."""
    spans = detect(text, kinds)
    parts, last = [], 0
    for span in spans:
        parts += [text[last : span.start], f"[{span.kind}]"]
        last = span.end
    parts.append(text[last:])
    return Redaction("".join(parts), spans)


def _overlap(a: Span, b: Span) -> int:
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def evaluate_redaction(
    texts: list[str],
    gold: list[list[Span]],
    hard: list[list[bool]] | None = None,
    min_cover: float = 1.0,
) -> pd.DataFrame:
    """Entity-level recall and precision of :func:`detect` by entity type.

    A gold entity is recalled when the predicted spans cover at least
    ``min_cover`` of its characters, whatever their type, because any
    placeholder removes it from the prompt. A predicted span is a true
    positive when it overlaps a gold entity. When ``hard`` marks entities
    written in forms outside the rules, recall is also split by form.
    ``leak rate`` is the share of texts in which at least one gold entity is
    not recalled.
    """
    hard = hard or [[False] * len(g) for g in gold]
    cols = ["entities", "recalled", "hard", "hard recalled", "predicted", "tp"]
    counts = {k: dict.fromkeys(cols, 0) for k in KINDS}
    leaks = []
    for text, truth, flags in zip(texts, gold, hard):
        pred = detect(text)
        leaked = False
        for g, is_hard in zip(truth, flags):
            ok = sum(_overlap(g, p) for p in pred) >= min_cover * (g.end - g.start)
            row = counts[g.kind]
            row["entities"] += 1
            row["recalled"] += ok
            row["hard"] += is_hard
            row["hard recalled"] += ok and is_hard
            leaked |= not ok
        for p in pred:
            counts[p.kind]["predicted"] += 1
            counts[p.kind]["tp"] += any(_overlap(p, g) for g in truth)
        leaks.append(leaked)
    table = pd.DataFrame(counts).T
    table.loc["all"] = table.sum()
    table = table.astype(float)

    def ratio(a: str, b: str) -> pd.Series:
        return table[a] / table[b].replace(0, np.nan)

    out = pd.DataFrame(
        {
            "entities": table["entities"].astype(int),
            "recall": ratio("recalled", "entities"),
            "recall, rule forms": (table["recalled"] - table["hard recalled"])
            / (table["entities"] - table["hard"]).replace(0, np.nan),
            "recall, other forms": ratio("hard recalled", "hard"),
            "predicted": table["predicted"].astype(int),
            "precision": ratio("tp", "predicted"),
        }
    )
    out["leak rate"] = np.nan
    out.loc["all", "leak rate"] = float(np.mean(leaks)) if leaks else np.nan
    return out.rename_axis("kind").reset_index()
