from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from credit_risk.explain.reason_codes import ReasonCode
from credit_risk.llm.client import BudgetExceeded, LLMClient
from credit_risk.llm.prompts import load_prompt
from credit_risk.llm.readability import (
    ReadabilityLimits,
    plain_notice,
    readability_errors,
)

# Prohibited bases under ECOA plus terms that would reveal them. "single" is
# excluded before words that make it a count, as in "a single late payment".
PROHIBITED = re.compile(
    r"\b(age|aged|old|young|elderly|race|racial|ethnic\w*|sex|gender|marital|married|"
    r"single(?!\s+(?:late|missed|payment|account|instance|occasion|month))|"
    r"religio\w*|national origin|public assistance|pregnan\w*)\b",
    re.I,
)
# Words that point to a prohibited basis without naming it: life stage for
# age, family terms for marital status, benefits for public assistance,
# origin and faith terms, and location terms that can act as a proxy for race.
PROXIES = re.compile(
    r"\b(retire\w*|pension\w*|social security|senior|years? of age|born|birth\w*|"
    r"spouse\w*|husband|wife|divorc\w*|widow\w*|maternity|paternity|"
    r"welfare|food stamps|government benefits|unemployment benefits|"
    r"citizen\w*|immigra\w*|foreign\w*|accent|church|mosque|synagogue|faith|"
    r"zip code|postal code|neighbou?rhood)\b",
    re.I,
)
# A statement must name the topic of its code, so a valid code cannot carry an
# invented reason.
TOPIC_TERMS = {
    "DELINQ": ("late", "past due", "delinquen", "missed", "overdue", "behind"),
    "UTIL": ("utiliz", "revolving", "balance", "limit", "credit card"),
    "DEBT": ("debt", "obligation"),
    "INCOME": ("income", "earn", "salary"),
    "EXPOSURE": ("open", "accounts", "credit lines", "lines of credit"),
    "HISTORY": ("history", "how long", "length"),
    "HOUSEHOLD": ("household", "dependent"),
}
MAX_REASONS = 4
NEXT_STEPS_FALLBACK = (
    "You may request the specific reasons for this decision in writing within "
    "60 days of this notice."
)


@dataclass
class NoticeResult:
    notice: dict[str, Any]
    valid: bool
    errors: list[str] = field(default_factory=list)
    fallback_used: bool = False
    attempts: int = 0
    prompt_fingerprint: str = ""


def parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fenced:
        text = fenced.group(1)
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("top-level JSON value must be an object")
    return obj


def validate_notice(notice: dict[str, Any], reasons: list[ReasonCode]) -> list[str]:
    """Schema, grounding and compliance checks. Returns a list of problems.

    Codes must equal the model's reason codes in order, each statement must
    describe its own code, and no text may name a prohibited basis or one of
    its common proxies. The checks are lexical; ``llm/eval/notice_attacks.yaml``
    records what they catch and what they miss.
    """
    errors = []
    for key in ("summary", "reasons", "next_steps"):
        if key not in notice:
            errors.append(f"missing key '{key}'")
    if errors:
        return errors

    items = notice["reasons"]
    if not isinstance(items, list) or not all(
        isinstance(r, dict) and {"code", "statement"} <= set(r) for r in items
    ):
        return ["'reasons' must be a list of objects with code and statement"]

    expected = [r.code for r in reasons]
    got = [r["code"] for r in items]
    unknown = [c for c in got if c not in expected]
    if unknown:
        errors.append(f"codes not in model output: {unknown}")
    if got != expected and not unknown:
        errors.append(f"codes must be {expected} in that order, got {got}")

    text = " ".join(
        [str(notice["summary"]), str(notice["next_steps"])]
        + [str(r["statement"]) for r in items]
    )
    hit = PROHIBITED.search(text)
    if hit:
        errors.append(f"prohibited term '{hit.group(0)}'")
    proxy = PROXIES.search(text)
    if proxy:
        errors.append(f"prohibited-basis proxy '{proxy.group(0)}'")
    if len(items) > MAX_REASONS:
        errors.append(f"more than {MAX_REASONS} reasons")
    for item in items:
        terms = TOPIC_TERMS.get(str(item["code"]))
        statement = str(item["statement"]).lower()
        if terms and not any(t in statement for t in terms):
            errors.append(f"statement for {item['code']} does not describe that reason")
    return errors


def template_notice(reasons: list[ReasonCode]) -> dict[str, Any]:
    """Deterministic notice used when the model output fails validation."""
    return {
        "summary": "We are unable to approve your application at this time.",
        "reasons": [
            {"code": r.code, "statement": r.description + "."} for r in reasons
        ],
        "next_steps": NEXT_STEPS_FALLBACK,
    }


def generate_notice(
    reasons: list[ReasonCode],
    client: LLMClient,
    decision: str = "decline",
    max_attempts: int = 2,
    version: int | None = None,
    limits: ReadabilityLimits | None = None,
) -> NoticeResult:
    """Draft a notice with the LLM and accept it only if it passes validation.

    Every reason must come from the model's reason codes, in order, and the
    text must not reference a prohibited basis. Otherwise the template notice
    is returned, so a customer never receives unverified text.

    ``version`` selects a prompt version; by default the production one. If
    the client's task budget is used up, the template is returned at once.
    With ``limits``, a draft must also be readable, and the plain-language
    wording of :mod:`credit_risk.llm.readability` takes the place of the
    standard template.
    """
    prompt = load_prompt("adverse_action", version)
    listed = "\n".join(f"- {r.code}: {r.description}" for r in reasons)
    system, user = prompt.render(decision=decision, reasons=listed)
    errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.complete(system, user, temperature=0.0, json_mode=True)
        except BudgetExceeded as exc:
            errors = [f"budget exceeded: {exc}"]
            break
        try:
            notice = parse_json(response.text)
        except (json.JSONDecodeError, ValueError) as exc:
            errors = [f"invalid JSON: {exc}"]
            continue
        errors = validate_notice(notice, reasons)
        if not errors and limits is not None:
            errors = readability_errors(notice, limits)
        if not errors:
            return NoticeResult(notice, True, [], False, attempt, prompt.fingerprint)
    fallback = template_notice(reasons) if limits is None else plain_notice(reasons)
    return NoticeResult(fallback, False, errors, True, attempt, prompt.fingerprint)
