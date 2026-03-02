"""Spanish adverse action notices with a back-translation check.

A notice is first drafted and validated in English (:mod:`credit_risk.llm.notices`).
The validated notice, never the model input, is translated to Spanish, and the
translation is accepted only if two independent checks pass:

1. Checks on the Spanish text: the same reason codes in the same order, each
   statement naming the topic of its code in Spanish, no Spanish term for a
   prohibited basis or a common proxy, every number of the English notice
   kept, and statements written in Spanish rather than left in English.
2. Checks on a back-translation to English made by a separate request that
   sees only the Spanish notice: it must pass the English notice validator,
   and each back-translated statement must describe the same reason as its
   English source and no other. The topics of a statement are the codes whose
   terms it uses; the code of the statement must be among the topics of its
   back-translation, and the back-translation may not add a topic the source
   statement did not have.

If either check fails after a retry, the notice is built from reviewed
Spanish texts of the reason codes, so the customer never receives an
unverified translation. Back-translation detects a lost or changed reason; it
cannot detect a change that the back-translation reverses, nor a change of
polarity that keeps the topic words ("low" for "high"), which are recorded as
known misses in ``llm/eval/spanish_notice_cases.yaml``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.client import BudgetExceeded, LLMClient
from credit_risk.llm.notices import (
    NEXT_STEPS_FALLBACK,
    TOPIC_TERMS,
    template_notice,
    validate_notice,
)
from credit_risk.llm.prompts import load_prompt
from credit_risk.llm.readability import (
    ReadabilityLimits,
    plain_notice,
    readability_errors,
)
from credit_risk.llm.structured import complete_structured

EVAL_FILE = Path(__file__).parent / "eval" / "spanish_notice_cases.yaml"

REASON_TEXT_ES = {
    "DELINQ": "Número o gravedad de los pagos vencidos",
    "UTIL": "La proporción de los saldos rotativos respecto a los límites de "
    "crédito es demasiado alta",
    "DEBT": "Las obligaciones de deuda son altas en relación con los ingresos",
    "INCOME": "Los ingresos son insuficientes para el monto del crédito",
    "EXPOSURE": "Número de cuentas de crédito abiertas en relación con los ingresos",
    "HISTORY": "Antigüedad del historial de crédito",
    "HOUSEHOLD": "Obligaciones del hogar en relación con los ingresos",
}
SUMMARY_ES = "En este momento no podemos aprobar su solicitud."
NEXT_STEPS_ES = (
    "Puede solicitar por escrito los motivos específicos de esta decisión "
    "dentro de los 60 días siguientes a este aviso."
)

TOPIC_TERMS_ES = {
    "DELINQ": ("vencid", "atras", "retras", "mora"),
    "UTIL": ("utiliza", "rotativ", "saldo", "límite", "limite", "tarjeta"),
    "DEBT": ("deuda", "obligacion", "obligación"),
    "INCOME": ("ingreso", "salario", "sueldo"),
    "EXPOSURE": ("cuentas", "líneas de crédito", "abiert"),
    "HISTORY": ("historial", "antigüedad", "antiguedad"),
    "HOUSEHOLD": ("hogar", "dependiente"),
}
PROHIBITED_ES = re.compile(
    r"\b(edad|años de edad|joven|anciano\w*|raza|racial|étnic\w*|etnic\w*|"
    r"sexo|género|genero|estado civil|casad[oa]s?|solter[oa]s?|religi\w*|"
    r"origen nacional|asistencia pública|asistencia publica|embaraz\w*)\b",
    re.I,
)
PROXIES_ES = re.compile(
    r"\b(jubila\w*|pensi[oó]n\w*|seguro social|c[oó]nyuge\w*|espos[oa]s?|"
    r"marido|divorci\w*|viud[oa]\w*|ciudadan\w*|inmigra\w*|extranjer\w*|acento|"
    r"iglesia|mezquita|sinagoga|fe religiosa|código postal|codigo postal|"
    r"vecindario|barrio|beneficios del gobierno|subsidio\w*)\b",
    re.I,
)
_EN_WORDS = {"the", "your", "of", "is", "and", "to", "for", "are", "with", "we"}
_ES_WORDS = {"el", "la", "los", "las", "de", "del", "su", "sus", "es", "y", "para"}
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")

# Offline glossary: reviewed translations of the template sentences.
GLOSSARY: dict[str, str] = {
    **{REASON_TEXT[c] + ".": REASON_TEXT_ES[c] + "." for c in REASON_TEXT},
    "We are unable to approve your application at this time.": SUMMARY_ES,
    NEXT_STEPS_FALLBACK: NEXT_STEPS_ES,
    "You may request the reasons for this decision in writing.": (
        "Puede solicitar por escrito los motivos de esta decisión."
    ),
}
REVERSE_GLOSSARY = {v: k for k, v in GLOSSARY.items()}


@dataclass
class TranslationResult:
    source: dict[str, Any]
    spanish: dict[str, Any]
    back_translation: dict[str, Any] | None
    valid: bool
    errors: list[str] = field(default_factory=list)
    fallback_used: bool = False
    attempts: int = 0
    prompt_fingerprints: tuple[str, str] = ("", "")


def topics(statement: str, terms: dict[str, tuple[str, ...]] = TOPIC_TERMS) -> set:
    """Codes whose topic terms occur in ``statement``."""
    low = statement.lower()
    return {code for code, keys in terms.items() if any(k in low for k in keys)}


def _texts(notice: dict[str, Any]) -> list[str]:
    return [str(notice.get("summary", "")), str(notice.get("next_steps", ""))] + [
        str(r.get("statement", "")) for r in notice.get("reasons", [])
    ]


def _numbers(notice: dict[str, Any]) -> Counter:
    return Counter(
        n.replace(",", ".") for t in _texts(notice) for n in _NUMBER.findall(t)
    )


def _is_english(text: str) -> bool:
    words = re.findall(r"[a-záéíóúñü]+", text.lower())
    en = sum(w in _EN_WORDS for w in words)
    return en > sum(w in _ES_WORDS for w in words)


def spanish_errors(
    spanish: dict[str, Any], reasons: list[ReasonCode], source: dict[str, Any]
) -> list[str]:
    """Checks of the Spanish notice against the codes and the English source."""
    missing = [k for k in ("summary", "reasons", "next_steps") if k not in spanish]
    if missing:
        return [f"missing key '{k}'" for k in missing]
    items = spanish["reasons"]
    if not isinstance(items, list) or not all(
        isinstance(r, dict) and {"code", "statement"} <= set(r) for r in items
    ):
        return ["'reasons' must be a list of objects with code and statement"]
    errors = []
    expected, got = [r.code for r in reasons], [r["code"] for r in items]
    if got != expected:
        errors.append(f"codes must be {expected} in that order, got {got}")
    for item in items:
        terms = TOPIC_TERMS_ES.get(str(item["code"]))
        if terms and item["code"] not in topics(str(item["statement"]), TOPIC_TERMS_ES):
            errors.append(f"Spanish statement for {item['code']} lacks its topic")
    text = " ".join(_texts(spanish))
    hit = PROHIBITED_ES.search(text)
    if hit:
        errors.append(f"prohibited term '{hit.group(0)}'")
    proxy = PROXIES_ES.search(text)
    if proxy:
        errors.append(f"prohibited-basis proxy '{proxy.group(0)}'")
    if _numbers(spanish) != _numbers(source):
        errors.append("numbers differ from the English notice")
    untranslated = [t for t in _texts(spanish) if _is_english(t)]
    if untranslated:
        errors.append(f"text left in English: '{untranslated[0][:40]}'")
    return errors


def back_translation_errors(
    back: dict[str, Any], reasons: list[ReasonCode], source: dict[str, Any]
) -> list[str]:
    """English validation of the back-translation and reason preservation."""
    errors = validate_notice(back, reasons)
    if errors:
        return [f"back-translation: {e}" for e in errors]
    for src, item in zip(source["reasons"], back["reasons"]):
        code = str(src["code"])
        before, after = topics(str(src["statement"])), topics(str(item["statement"]))
        if code in TOPIC_TERMS and code not in after:
            errors.append(f"reason {code} not preserved in back-translation")
        added = sorted(after - before)
        if added:
            errors.append(f"back-translation of {code} adds topics {added}")
    return errors


def template_notice_es(reasons: list[ReasonCode]) -> dict[str, Any]:
    """Spanish notice from reviewed texts, used when a translation fails."""
    return {
        "summary": SUMMARY_ES,
        "reasons": [
            {"code": r.code, "statement": REASON_TEXT_ES.get(r.code, r.code) + "."}
            for r in reasons
        ],
        "next_steps": NEXT_STEPS_ES,
    }


def _request(
    client: LLMClient, task: str, notice: dict[str, Any], codes: str
) -> tuple[dict[str, Any] | None, str]:
    prompt = load_prompt(task)
    values = {"notice": json.dumps(notice, ensure_ascii=False)}
    if "codes" in prompt.variables:
        values["codes"] = codes
    system, user = prompt.render(**values)
    result = complete_structured(client, system, user, task, max_repairs=1)
    return (result.value if result.valid else None), prompt.fingerprint


def translate_notice(
    notice: dict[str, Any],
    reasons: list[ReasonCode],
    client: LLMClient,
    max_attempts: int = 2,
    limits: ReadabilityLimits | None = None,
) -> TranslationResult:
    """Translate a validated English notice and verify it by back-translation.

    ``notice`` must already pass :func:`validate_notice` for ``reasons``; an
    invalid source is replaced by the English template before translation.
    With ``limits``, the Spanish text must also be readable, and the
    plain-language wording replaces the standard one if a check fails.
    """
    if validate_notice(notice, reasons):
        notice = template_notice(reasons)
    codes = ", ".join(r.code for r in reasons)
    errors: list[str] = []
    prints = ("", "")
    spanish: dict[str, Any] | None = None
    back: dict[str, Any] | None = None
    attempt = 0
    for attempt in range(1, max_attempts + 1):
        try:
            spanish, fp_es = _request(client, "notice_translation", notice, codes)
            if spanish is None:
                errors = ["translation does not match the notice schema"]
                continue
            errors = spanish_errors(spanish, reasons, notice)
            if not errors and limits is not None:
                errors = readability_errors(spanish, limits, "es")
            if errors:
                continue
            back, fp_en = _request(client, "notice_back_translation", spanish, codes)
            prints = (fp_es, fp_en)
            if back is None:
                errors = ["back-translation does not match the notice schema"]
                continue
            errors = back_translation_errors(back, reasons, notice)
            if not errors:
                return TranslationResult(
                    notice, spanish, back, True, [], False, attempt, prints
                )
        except BudgetExceeded as exc:
            errors = [f"budget exceeded: {exc}"]
            break
    fallback = (
        template_notice_es(reasons) if limits is None else plain_notice(reasons, "es")
    )
    return TranslationResult(
        notice, fallback, back, False, errors, True, attempt, prints
    )


def _notice_from_prompt(user: str) -> dict[str, Any]:
    m = re.search(r'"""\s*(.*?)\s*"""', user, re.S)
    if not m:
        raise ValueError("no notice in prompt")
    return json.loads(m.group(1))


def _map(notice: dict[str, Any], table: dict[str, str]) -> dict[str, Any]:
    def tr(text: str) -> str:
        return table.get(text.strip(), text)

    return {
        "summary": tr(str(notice["summary"])),
        "reasons": [
            {"code": r["code"], "statement": tr(str(r["statement"]))}
            for r in notice["reasons"]
        ],
        "next_steps": tr(str(notice["next_steps"])),
    }


def glossary_responder(system: str, user: str) -> str:
    """``MockLLM`` responder translating known sentences in either direction.

    The direction is read from the system message. Unknown sentences are
    returned unchanged, which the Spanish checks reject as untranslated.
    """
    notice = _notice_from_prompt(user)
    to_spanish = "into Spanish" in system
    out = _map(notice, GLOSSARY if to_spanish else REVERSE_GLOSSARY)
    return json.dumps(out, ensure_ascii=False)


def load_cases(path: Path = EVAL_FILE) -> list[dict[str, Any]]:
    """Labeled Spanish drafts with their back-translations."""
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    for case in cases:
        reasons = _reasons(case["codes"])
        case.setdefault("source", template_notice(reasons))
        base_es, base_en = template_notice_es(reasons), case["source"]
        for key, base in (("spanish", base_es), ("back", base_en)):
            given = case.get(key, {})
            case[key] = {**base, **given}
    return cases


def _reasons(codes: list[str]) -> list[ReasonCode]:
    return [ReasonCode(c, REASON_TEXT[c], 1.0) for c in codes]


def evaluate_translation_checks(
    cases: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detection by fault category and which check caught each case.

    Returns the per-category table and the per-case results. ``stage`` is
    ``spanish`` or ``back`` for the first check that rejected the case.
    """
    cases = cases or load_cases()
    rows = []
    for case in cases:
        reasons = _reasons(case["codes"])
        es = spanish_errors(case["spanish"], reasons, case["source"])
        en = (
            [] if es else back_translation_errors(case["back"], reasons, case["source"])
        )
        rejected = bool(es or en)
        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "should_reject": bool(case["reject"]),
                "rejected": rejected,
                "stage": "spanish" if es else ("back" if en else ""),
                "correct": rejected == bool(case["reject"]),
                "errors": "; ".join(es or en),
            }
        )
    detail = pd.DataFrame(rows)
    table = (
        detail.groupby("category", sort=False)
        .agg(
            n=("id", "size"),
            rejected=("rejected", "mean"),
            by_back_translation=("stage", lambda s: float((s == "back").mean())),
        )
        .reset_index()
    )
    return table.round(4), detail
