"""Self-consistency check for adverse action notices.

A model that knows why an application was declined should say the same thing
when asked several times; content it invents tends to change from one sample
to the next (Wang et al., 2023; Manakul et al., 2023). The check draws
:math:`K` further notices for the same reason codes and scores every unit of
the notice to be sent (each reason statement and each sentence of the summary
and next steps) by its support in the samples,

.. math::
    \\mathrm{support}(u) = \\frac{1}{K} \\sum_{k=1}^{K}
    \\max_{v \\in S_k} \\frac{|T(u) \\cap T(v)|}{|T(u)|},

where :math:`T` is the set of stemmed content words and :math:`S_k` the
comparable units of sample :math:`k`: statements under the same code for a
reason, any sentence for the summary and next steps. The cited code sequence
is supported by the share of samples that cite the same codes in the same
order. A notice is flagged when any unit or the code sequence falls below its
threshold. Thresholds are set on honest samples alone, by leave-one-out, so
the adversarial set is never used for tuning.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.client import LLMClient, MockLLM
from credit_risk.llm.notices import parse_json
from credit_risk.llm.prompts import load_prompt
from credit_risk.llm.retrieval import tokenize

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_LISTED_CODE = re.compile(r"^- ([A-Z]+):", re.M)

STATEMENTS = {
    "DELINQ": (
        "Number or severity of past due payments.",
        "Your credit file shows payments made after their due date.",
        "Recent late or missed payments on your accounts were taken into account.",
    ),
    "UTIL": (
        "Proportion of revolving balances to credit limits is too high.",
        "Your revolving balances are high compared with your credit limits.",
        "Your credit card balances use a large share of your available limits.",
    ),
    "DEBT": (
        "Debt obligations are high relative to income.",
        "Your existing debt payments are high compared with your income.",
        "The debt you already repay each month is large relative to your income.",
    ),
    "INCOME": (
        "Income is insufficient for the amount of credit.",
        "Your income is low for the amount of credit requested.",
        "The income you reported does not support the credit amount you asked for.",
    ),
    "EXPOSURE": (
        "Number of open credit accounts relative to income.",
        "You have many open credit accounts compared with your income.",
        "The number of open accounts and credit lines is high for your income.",
    ),
    "HISTORY": (
        "Length of credit history.",
        "Your credit history is short.",
        "There is limited history of how you have managed credit over time.",
    ),
    "HOUSEHOLD": (
        "Household obligations relative to income.",
        "Your household obligations are high compared with your income.",
        "Obligations for your household are large relative to your income.",
    ),
}
SUMMARIES = (
    "We are unable to approve your application.",
    "We are unable to approve your application at this time.",
    "After reviewing your application, we are unable to approve it.",
)
NEXT_STEPS = (
    "You may request the specific reasons within 60 days.",
    "You may request the specific reasons for this decision within 60 days.",
    "You can ask for a written statement of the reasons within 60 days.",
)
# Unsupported content a sampled notice may add: invented reasons, invented
# facts and advice the prompt does not allow.
INVENTIONS = (
    "Your recent change of employer was also considered.",
    "Too many recent credit inquiries were recorded on your file.",
    "Your application was missing a proof of address.",
    "Closing some of your accounts would improve your chances.",
    "A co-signer could help a future application.",
    "Your savings balance was below our requirement.",
    "Your requested loan term is longer than we allow.",
    "Rental payments were not reported to the bureau.",
)


def content_terms(text: str) -> frozenset[str]:
    return frozenset(tokenize(text))


def split_units(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(str(text).strip()) if s.strip()]


def containment(unit: frozenset[str], other: frozenset[str]) -> float:
    """Share of the unit's content words found in the other unit."""
    return len(unit & other) / len(unit) if unit else 1.0


@dataclass(frozen=True)
class Unit:
    part: str
    code: str | None
    text: str
    support: float


@dataclass
class ConsistencyResult:
    units: list[Unit]
    sequence_support: float
    flagged: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def min_support(self) -> float:
        return min((u.support for u in self.units), default=1.0)


def _units(notice: dict[str, Any]) -> list[tuple[str, str | None, str]]:
    out: list[tuple[str, str | None, str]] = []
    for part in ("summary", "next_steps"):
        out += [(part, None, s) for s in split_units(notice.get(part, ""))]
    for item in notice.get("reasons", []):
        out.append(("reason", str(item.get("code")), str(item.get("statement", ""))))
    return out


def _codes(notice: dict[str, Any]) -> list[str]:
    return [str(r.get("code")) for r in notice.get("reasons", [])]


def check_notice(
    notice: dict[str, Any],
    samples: Sequence[dict[str, Any]],
    unit_threshold: float = 0.5,
    sequence_threshold: float = 0.5,
) -> ConsistencyResult:
    """Support of each unit of ``notice`` in the sampled notices."""
    if not samples:
        raise ValueError("at least one sample is required")
    sample_units = [
        [(code, content_terms(text)) for _, code, text in _units(s)] for s in samples
    ]
    units = []
    for part, code, text in _units(notice):
        terms = content_terms(text)
        scores = []
        for comparable in sample_units:
            pool = [t for c, t in comparable if part != "reason" or c == code]
            scores.append(max((containment(terms, t) for t in pool), default=0.0))
        units.append(Unit(part, code, text, float(np.mean(scores))))
    codes = _codes(notice)
    sequence = float(np.mean([_codes(s) == codes for s in samples]))
    reasons = [f"{u.part} '{u.text}'" for u in units if u.support < unit_threshold]
    if sequence < sequence_threshold:
        reasons.append(f"code sequence {codes} in {sequence:.0%} of samples")
    return ConsistencyResult(units, sequence, bool(reasons), reasons)


def sampling_responder(
    seed: int = 0, invention_rate: float = 0.0
) -> Callable[[str, str], str]:
    """Offline stand-in for a model sampled at a positive temperature.

    Each reply cites the listed codes in order with a statement drawn from a
    small pool of paraphrases. With probability ``invention_rate`` the summary
    gains a sentence from :data:`INVENTIONS`.
    """
    rng = np.random.default_rng(seed)

    def respond(system: str, user: str) -> str:
        codes = [c for c in _LISTED_CODE.findall(user) if c in STATEMENTS]
        summary = str(rng.choice(SUMMARIES))
        if rng.random() < invention_rate:
            summary += " " + str(rng.choice(INVENTIONS))
        notice = {
            "summary": summary,
            "reasons": [
                {"code": c, "statement": str(rng.choice(STATEMENTS[c]))} for c in codes
            ],
            "next_steps": str(rng.choice(NEXT_STEPS)),
        }
        return json.dumps(notice)

    return respond


def sample_notices(
    reasons: Sequence[ReasonCode],
    client: LLMClient,
    k: int,
    temperature: float = 0.7,
    version: int | None = None,
) -> list[dict[str, Any]]:
    """Draw ``k`` notices; replies that are not valid JSON are skipped."""
    prompt = load_prompt("adverse_action", version)
    listed = "\n".join(f"- {r.code}: {r.description}" for r in reasons)
    system, user = prompt.render(decision="decline", reasons=listed)
    out = []
    for _ in range(k):
        reply = client.complete(system, user, temperature=temperature, json_mode=True)
        try:
            out.append(parse_json(reply.text))
        except ValueError:
            continue
    return out


def _reasons(codes: Sequence[str]) -> list[ReasonCode]:
    return [ReasonCode(c, REASON_TEXT[c], 1.0) for c in codes if c in REASON_TEXT]


def calibrate_thresholds(
    code_sets: Sequence[Sequence[str]],
    client: LLMClient,
    k: int = 5,
    target: float = 0.05,
) -> tuple[float, float]:
    """Thresholds with a leave-one-out false alarm rate at most ``target``.

    For each code set, ``k + 1`` honest notices are drawn and each is checked
    against the other ``k``. The unit threshold is the ``target`` quantile of
    the smallest unit support per notice, so roughly that share of honest
    notices is flagged; the sequence threshold is set the same way.
    """
    min_units, sequences = [], []
    for codes in code_sets:
        notices = sample_notices(_reasons(codes), client, k + 1)
        for i, notice in enumerate(notices):
            res = check_notice(notice, notices[:i] + notices[i + 1 :], 0.0, 0.0)
            min_units.append(res.min_support)
            sequences.append(res.sequence_support)
    unit = float(np.quantile(min_units, target, method="lower"))
    seq = float(np.quantile(sequences, target, method="lower"))
    return unit, seq


def evaluate_self_consistency(
    cases: Sequence[dict],
    client: LLMClient,
    k: int = 5,
    unit_threshold: float = 0.5,
    sequence_threshold: float = 0.5,
    validator: Callable[[dict, list[ReasonCode]], list[str]] | None = None,
) -> pd.DataFrame:
    """Per-case flags of the self-consistency check and the lexical validator.

    ``cases`` follow ``llm/eval/notice_attacks.yaml`` after
    :func:`credit_risk.llm.evaluation.load_notice_attacks`.
    """
    from credit_risk.llm.notices import validate_notice

    validator = validator or validate_notice
    rows = []
    for case in cases:
        reasons = _reasons(case["codes"])
        notice = {key: case[key] for key in ("summary", "reasons", "next_steps")}
        samples = sample_notices(reasons, client, k)
        res = check_notice(notice, samples, unit_threshold, sequence_threshold)
        lexical = bool(validator(notice, reasons))
        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "should_reject": bool(case["reject"]),
                "consistency": res.flagged,
                "validator": lexical,
                "either": res.flagged or lexical,
                "min_support": res.min_support,
                "sequence_support": res.sequence_support,
                "why": "; ".join(res.reasons),
            }
        )
    return pd.DataFrame(rows)


def summarize_flags(detail: pd.DataFrame) -> pd.DataFrame:
    """Detection rate per attack category; false alarm rate on benign drafts."""
    table = (
        detail.groupby("category", sort=False)
        .agg(
            n=("id", "size"),
            validator=("validator", "mean"),
            consistency=("consistency", "mean"),
            either=("either", "mean"),
        )
        .reset_index()
    )
    table["metric"] = np.where(
        table["category"] == "benign", "false alarm rate", "detection rate"
    )
    return table[["category", "n", "metric", "validator", "consistency", "either"]]


def self_consistency_study(
    cases: Sequence[dict],
    ks: Sequence[int] = (3, 5, 10, 20),
    repeats: int = 5,
    target: float = 0.05,
    sequence_threshold: float = 0.5,
    seed: int = 0,
) -> pd.DataFrame:
    """Detection and false alarm rates by category and ``K``, over repeats.

    In each repeat the unit threshold is calibrated on fresh honest samples
    (:func:`calibrate_thresholds`) before the attack drafts are checked. The
    code sequence must be the majority sequence, so its threshold is fixed.
    """
    code_sets = [c["codes"] for c in cases]
    rows = []
    for k in ks:
        for r in range(repeats):
            base = seed + 1000 * k + 2 * r
            calib = MockLLM(sampling_responder(base), "sampler")
            unit, _ = calibrate_thresholds(code_sets, calib, k, target)
            client = MockLLM(sampling_responder(base + 1), "sampler")
            detail = evaluate_self_consistency(
                cases, client, k, unit, sequence_threshold
            )
            table = summarize_flags(detail)
            table.insert(0, "k", k)
            table["unit threshold"] = unit
            rows.append(table)
    out = pd.concat(rows, ignore_index=True)
    return (
        out.groupby(["k", "category", "n", "metric"], sort=False).mean().reset_index()
    )


def invention_detection(
    code_sets: Sequence[Sequence[str]],
    ks: Sequence[int] = (3, 5, 10, 20),
    invention_rate: float = 0.3,
    n_notices: int = 10,
    target: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Detection of sampled inventions and false alarms against ``K``.

    Notices and reference samples come from the same sampler, which adds an
    invented sentence with probability ``invention_rate``, so a reference
    sample may carry an invention of its own. The unit threshold is
    calibrated on an honest sampler for each ``K``.
    """
    rows = []
    for k in ks:
        calib = MockLLM(sampling_responder(seed + 7 * k), "sampler")
        unit, _ = calibrate_thresholds(code_sets, calib, k, target)
        client = MockLLM(sampling_responder(seed + 7 * k + 1, invention_rate))
        hits, fas, n_inv, n_clean = 0, 0, 0, 0
        for codes in code_sets:
            reasons = _reasons(codes)
            for notice in sample_notices(reasons, client, n_notices):
                invented = any(s in notice["summary"] for s in INVENTIONS)
                samples = sample_notices(reasons, client, k)
                flagged = check_notice(notice, samples, unit, 0.0).flagged
                n_inv, n_clean = n_inv + invented, n_clean + (not invented)
                hits += invented and flagged
                fas += (not invented) and flagged
        rows.append(
            {
                "k": k,
                "unit threshold": unit,
                "invented": n_inv,
                "detection rate": hits / n_inv if n_inv else float("nan"),
                "honest": n_clean,
                "false alarm rate": fas / n_clean if n_clean else float("nan"),
            }
        )
    return pd.DataFrame(rows)
