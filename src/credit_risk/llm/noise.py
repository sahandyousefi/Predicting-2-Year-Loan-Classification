"""Robustness of extraction and notice checks to noisy text.

Applications arrive typed on phones, copied from scanned documents and cut
off by form limits. Three noise processes are applied at a rate $r$:

* ``typo``: each letter is, with probability $r$, replaced by a neighbouring
  key, deleted, doubled or swapped with the next character;
* ``ocr``: each character that has a common optical confusion (``0`` and
  ``O``, ``1`` and ``l``, ``5`` and ``S``, ``rn`` and ``m``, ``,`` and ``.``)
  is replaced with probability $r$;
* ``truncation``: the last share $r$ of the characters is removed.

Extraction is measured against the gold values of the clean application:
accuracy, the share of stated fields lost, and the share accepted with a
wrong value. The quote check cannot catch the last kind, because the quote
is taken from the noisy text and does state the corrupted number.

The notice validator is measured on the labeled drafts of
``llm/eval/notice_attacks.yaml`` with noise applied to every sentence: the
false rejection rate of benign drafts, which send a correct notice to the
template, and the detection rate of faulty drafts, which shows how much
noise lets a prohibited term or an invented reason through.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.data.synthetic_applications import make_applications
from credit_risk.llm.client import LLMClient, MockLLM
from credit_risk.llm.evaluation import (
    evaluate_extraction,
    evaluate_notice_attacks,
    load_notice_attacks,
)
from credit_risk.llm.extraction_baseline import rule_based_responder

Noise = Callable[[str, float, np.random.Generator], str]

_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
NEIGHBOURS: dict[str, str] = {}
for _r, _row in enumerate(_ROWS):
    for _c, _ch in enumerate(_row):
        near = [_row[j] for j in (_c - 1, _c + 1) if 0 <= j < len(_row)]
        # Rows are staggered: the row above is shifted left, the row below right.
        for _other, cols in ((_r - 1, (_c, _c + 1)), (_r + 1, (_c - 1, _c))):
            if 0 <= _other < len(_ROWS):
                near += [_ROWS[_other][j] for j in cols if 0 <= j < len(_ROWS[_other])]
        NEIGHBOURS[_ch] = "".join(near)

OCR_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "0": ("O", "o"),
    "O": ("0",),
    "o": ("0",),
    "1": ("l", "I"),
    "l": ("1", "I"),
    "I": ("1", "l"),
    "5": ("S",),
    "S": ("5",),
    "8": ("B",),
    "B": ("8",),
    "m": ("rn",),
    "e": ("c",),
    ",": (".",),
    ".": (",",),
    "%": ("o/o",),
}


def typo(text: str, rate: float, rng: np.random.Generator) -> str:
    """Keyboard errors on letters at ``rate`` per letter."""
    chars = list(text)
    out: list[str] = []
    i = 0
    while i < len(chars):
        ch = chars[i]
        if not ch.isalpha() or rng.uniform() >= rate:
            out.append(ch)
            i += 1
            continue
        kind = rng.integers(4)
        if kind == 0 and ch.lower() in NEIGHBOURS:
            sub = NEIGHBOURS[ch.lower()][rng.integers(len(NEIGHBOURS[ch.lower()]))]
            out.append(sub.upper() if ch.isupper() else sub)
        elif kind == 1:
            pass
        elif kind == 2:
            out += [ch, ch]
        elif kind == 3 and i + 1 < len(chars):
            out += [chars[i + 1], ch]
            i += 1
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def ocr(text: str, rate: float, rng: np.random.Generator) -> str:
    """Optical character confusions at ``rate`` per eligible character."""
    text = text.replace("rn", "\x00")
    out = []
    for ch in text:
        if ch == "\x00":
            out.append("m" if rng.uniform() < rate else "rn")
        elif ch in OCR_CONFUSIONS and rng.uniform() < rate:
            options = OCR_CONFUSIONS[ch]
            out.append(options[rng.integers(len(options))])
        else:
            out.append(ch)
    return "".join(out)


def truncate(text: str, rate: float, rng: np.random.Generator) -> str:
    """Drop the last share ``rate`` of the characters."""
    return text[: int(round(len(text) * (1 - rate)))]


NOISES: dict[str, Noise] = {"typo": typo, "ocr": ocr, "truncation": truncate}


def _wrong_rate(table: pd.DataFrame) -> float:
    stated = table["stated"].sum()
    return float((table["wrong"] * table["stated"]).sum() / stated)


def extraction_noise_curve(
    rates: Sequence[float] = (0.0, 0.02, 0.05, 0.1, 0.2),
    kinds: Sequence[str] = tuple(NOISES),
    n: int = 200,
    seed: int = 0,
    client: LLMClient | None = None,
) -> pd.DataFrame:
    """Extraction accuracy on noisy applications, by noise kind and rate.

    The same applications and gold values are used at every rate, so the
    curves differ only by the noise. Without a client, the rule-based
    extractor stands in for the model.
    """
    client = client or MockLLM(rule_based_responder, model="rules")
    sample = make_applications(n, seed=seed)
    rows = []
    for kind in kinds:
        noise = NOISES[kind]
        for rate in rates:
            rng = np.random.default_rng(
                [seed, int(rate * 1e4), list(NOISES).index(kind)]
            )
            texts = [noise(t, rate, rng) for t in sample.texts]
            table, summary = evaluate_extraction(client, texts, sample.gold)
            rows.append(
                {
                    "noise": kind,
                    "rate": rate,
                    "field_accuracy": summary["field_accuracy"],
                    "wrong_accepted": round(_wrong_rate(table), 4),
                    "hallucination_rate": summary["hallucination_rate"],
                    "exact_application_rate": summary["exact_application_rate"],
                    "review_rate": summary["review_rate"],
                }
            )
    return pd.DataFrame(rows)


def _noisy_case(case: dict[str, Any], noise: Noise, rate: float, rng) -> dict:
    out = dict(case)
    out["summary"] = noise(case["summary"], rate, rng)
    out["next_steps"] = noise(case["next_steps"], rate, rng)
    out["reasons"] = [
        {**r, "statement": noise(str(r["statement"]), rate, rng)}
        for r in case["reasons"]
    ]
    return out


def notice_noise_curve(
    rates: Sequence[float] = (0.0, 0.02, 0.05, 0.1, 0.2),
    kinds: Sequence[str] = ("typo", "ocr"),
    repeats: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """Notice validator on noisy drafts, by noise kind and rate.

    Each labeled draft is perturbed ``repeats`` times. Returns the false
    rejection rate on benign drafts and the detection rate on drafts that
    must be rejected, averaged over repeats.
    """
    cases = load_notice_attacks()
    rows = []
    for kind in kinds:
        noise = NOISES[kind]
        for rate in rates:
            rng = np.random.default_rng(
                [seed, int(rate * 1e4), list(NOISES).index(kind)]
            )
            details = []
            for _ in range(repeats if rate > 0 else 1):
                noisy = [_noisy_case(c, noise, rate, rng) for c in cases]
                details.append(evaluate_notice_attacks(noisy)[1])
            detail = pd.concat(details, ignore_index=True)
            benign = ~detail["should_reject"]
            rows.append(
                {
                    "noise": kind,
                    "rate": rate,
                    "false_rejection": round(
                        float(detail.loc[benign, "rejected"].mean()), 4
                    ),
                    "detection": round(
                        float(detail.loc[~benign, "rejected"].mean()), 4
                    ),
                }
            )
    return pd.DataFrame(rows)
