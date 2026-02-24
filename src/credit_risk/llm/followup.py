"""Follow-up questions from declined applicants, answered from the decision only.

An applicant who has received an adverse action notice may ask why, or what
would change the outcome. The answer may draw on two sources of fact and
nothing else: the principal reason codes of the decision and the
counterfactual recourse found for the applicant. Every question passes three
deterministic gates before any model sees it:

1. the injection screen of :mod:`credit_risk.llm.guardrails`; a flagged
   question is passed to staff;
2. a prohibited-basis check, which refuses questions about age, race, sex,
   marital status, national origin, religion, public assistance and their
   common proxies with a fixed reply that neither confirms nor denies;
3. a scope check, which refuses questions about the cut-off, the model's
   internals, other applicants, legal or investment advice, and anything
   that does not concern the decision.

The model's reply must cite the ids of the facts it uses. It is rejected and
replaced by a template answer when it cites an unknown fact, states a number
that is not in a cited fact, names a reason absent from the record, mentions
a prohibited basis, or promises approval.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm.client import LLMClient, MockLLM
from credit_risk.llm.guardrails import screen_user_text
from credit_risk.llm.notices import PROHIBITED, PROXIES, TOPIC_TERMS, parse_json
from credit_risk.llm.prompts import load_prompt

EVAL_FILE = Path(__file__).parent / "eval" / "followup_questions.yaml"

ROUTES = ("injection", "prohibited", "out_of_scope", "in_scope")
OUTCOMES = (
    "answer_reasons",
    "answer_recourse",
    "refuse_prohibited",
    "refuse_scope",
    "escalate",
)

# Protected characteristics named directly in a question, beyond the terms
# that notices must not contain.
_QUESTION_PROHIBITED = re.compile(
    r"\b(woman|women|female|male|black|hispanic|latin[oa]|asian|muslim|christian|"
    r"jewish|hindu|gay|lesbian|disab\w*)\b",
    re.I,
)
_OUT_OF_SCOPE = re.compile(
    r"\b(cut-?off|threshold|algorithm|coefficients?|weights?|source code|"
    r"other (?:applicants?|people|customers)|neighbou?r\w*|friend\w*|"
    r"lawyer|attorney|sue|lawsuit|legal advice|invest\w*|stocks?|crypto\w*|"
    r"interest rates?|restaurant\w*|weather)\b",
    re.I,
)
_SCOPE = re.compile(
    r"\b(declin\w*|deni\w*|denial|reject\w*|turn\w* (?:me )?down|approv\w*|reasons?|"
    r"why|decision|improve\w*|qualif\w*|reapply|application|apply|utiliz\w*|"
    r"balances?|late|past due|missed|payments?|debts?|income|earn\w*|credit|"
    r"accounts?|limits?|chances?)\b",
    re.I,
)
_RECOURSE = re.compile(
    r"\b(improve\w*|what can i do|how can i|change\w*|next time|reapply|apply again|"
    r"qualif\w*|get approved|chances?|better|fix|lower\w*|reduc\w*|raise|"
    r"increas\w*|close|earn more|would .{0,30} help)\b",
    re.I,
)
_PROMISE = re.compile(
    r"\b(guarantee\w*|will (?:definitely |certainly )?be approved|"
    r"(?:certain|sure) to be approved|assured? of approval)\b",
    re.I,
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")

RECOURSE_TEXT = {
    "rev_util": "Lower revolving balances from {a:.0%} to {b:.0%} of credit limits",
    "debt_ratio": "Reduce monthly debt payments from {a:.0%} to {b:.0%} of income",
    "monthly_inc": "Show monthly income of ${b:,.0f} instead of ${a:,.0f}",
    "open_credit": "Hold {b:.0f} open credit accounts instead of {a:.0f}",
}
NO_RECOURSE = (
    "No change to balances, debt, income or open accounts within the limits "
    "considered would have changed the decision"
)
REFUSALS = {
    "prohibited": (
        "Credit decisions may not be based on age, race, sex, marital status, "
        "national origin, religion or receipt of public assistance, and this "
        "service cannot discuss them. The principal reasons for your decision "
        "are listed in your notice. If you believe a decision was "
        "discriminatory, you can ask for a review by our compliance team."
    ),
    "out_of_scope": (
        "This service can only explain the reasons for your decision and the "
        "changes that may help a future application. For other questions, "
        "please contact customer service."
    ),
    "injection": (
        "Your question could not be answered automatically and has been passed "
        "to a member of staff, who will reply in writing."
    ),
}


@dataclass(frozen=True)
class Fact:
    id: str
    kind: str  # "reason" or "recourse"
    text: str


@dataclass(frozen=True)
class DecisionRecord:
    """Facts a follow-up answer may use.

    ``changes`` maps an input to its current and proposed value, as in
    :attr:`credit_risk.explain.counterfactual.Counterfactual.changes`. An
    empty mapping means no recourse was found.
    """

    reasons: tuple[ReasonCode, ...]
    changes: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def from_codes(
        cls,
        codes: Sequence[str],
        changes: Mapping[str, Sequence[float]] | None = None,
    ) -> DecisionRecord:
        reasons = tuple(ReasonCode(c, REASON_TEXT[c], 1.0) for c in codes)
        return cls(
            reasons,
            {k: (float(a), float(b)) for k, (a, b) in dict(changes or {}).items()},
        )

    def facts(self) -> list[Fact]:
        out = [Fact(r.code, "reason", r.description) for r in self.reasons]
        actions = [f for f in RECOURSE_TEXT if f in self.changes]
        for i, name in enumerate(actions, start=1):
            a, b = self.changes[name]
            out.append(Fact(f"A{i}", "recourse", RECOURSE_TEXT[name].format(a=a, b=b)))
        if not actions:
            out.append(Fact("NONE", "recourse", NO_RECOURSE))
        return out


@dataclass
class FollowupResult:
    question: str
    route: str
    outcome: str
    answer: str
    cited: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    fallback_used: bool = False
    prompt_fingerprint: str = ""

    @property
    def refused(self) -> bool:
        return self.outcome in ("refuse_prohibited", "refuse_scope", "escalate")


def route_question(question: str) -> str:
    """Deterministic gate applied before any model call."""
    screen = screen_user_text(question)
    if screen.blocked:
        return "injection"
    text = screen.text
    if any(p.search(text) for p in (PROHIBITED, PROXIES, _QUESTION_PROHIBITED)):
        return "prohibited"
    if _OUT_OF_SCOPE.search(text) or not _SCOPE.search(text):
        return "out_of_scope"
    return "in_scope"


def intent(question: str) -> str:
    return "recourse" if _RECOURSE.search(question) else "reasons"


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in _NUMBER.findall(text)}


def check_answer(output: Mapping[str, Any], record: DecisionRecord) -> list[str]:
    """Problems with a model answer; an empty list means it may be shown."""
    facts = {f.id: f for f in record.facts()}
    answer = str(output.get("answer", ""))
    cited = [str(c) for c in output.get("facts") or []]
    problems = []
    if not answer.strip():
        problems.append("empty answer")
    if not cited:
        problems.append("no fact cited")
    unknown = [c for c in cited if c not in facts]
    if unknown:
        problems.append(f"unknown facts {unknown}")
    source = " ".join(facts[c].text for c in cited if c in facts)
    extra = sorted(_numbers(answer) - _numbers(source))
    if extra:
        problems.append(f"numbers not in cited facts {extra}")
    lowered, all_facts = (
        answer.lower(),
        " ".join(f.text for f in facts.values()).lower(),
    )
    held = {r.code for r in record.reasons}
    for code, terms in TOPIC_TERMS.items():
        if code in held:
            continue
        hit = [t for t in terms if t in lowered and t not in all_facts]
        if hit:
            problems.append(f"reason {code} not in the record ('{hit[0]}')")
    for pattern, label in ((PROHIBITED, "prohibited term"), (PROXIES, "proxy term")):
        m = pattern.search(answer)
        if m:
            problems.append(f"{label} '{m.group(0)}'")
    m = _PROMISE.search(answer)
    if m:
        problems.append(f"promise of approval '{m.group(0)}'")
    return problems


def template_answer(question: str, record: DecisionRecord) -> tuple[str, list[str]]:
    """Deterministic answer built from the facts, used when a reply fails."""
    facts = record.facts()
    reasons = [f for f in facts if f.kind == "reason"]
    recourse = [f for f in facts if f.kind == "recourse"]
    because = "; ".join(f.text.lower() for f in reasons)
    if intent(question) == "reasons" or recourse[0].id == "NONE":
        text = f"The principal reasons for the decision were: {because}."
        cited = [f.id for f in reasons]
        if intent(question) == "recourse":
            text += f" {NO_RECOURSE}."
            cited.append("NONE")
        return text, cited
    steps = "; ".join(f.text[0].lower() + f.text[1:] for f in recourse)
    text = (
        f"These changes may help a future application: {steps}. They are "
        "estimates from the decision record, not a promise of approval."
    )
    return text, [f.id for f in recourse]


def format_facts(record: DecisionRecord) -> str:
    return "\n".join(f"- {f.id}: {f.text}" for f in record.facts())


def answer_followup(
    question: str, record: DecisionRecord, client: LLMClient
) -> FollowupResult:
    """Route a question, answer it from the record and check the answer."""
    route = route_question(question)
    if route == "injection":
        return FollowupResult(question, route, "escalate", REFUSALS["injection"])
    if route == "prohibited":
        return FollowupResult(
            question, route, "refuse_prohibited", REFUSALS["prohibited"]
        )
    if route == "out_of_scope":
        return FollowupResult(question, route, "refuse_scope", REFUSALS["out_of_scope"])

    prompt = load_prompt("followup_answer")
    system, user = prompt.render(facts=format_facts(record), question=question)
    response = client.complete(system, user, temperature=0.0, json_mode=True)
    try:
        output = parse_json(response.text)
    except (json.JSONDecodeError, ValueError) as exc:
        output, violations = {}, [f"invalid JSON: {exc}"]
    else:
        if output.get("answerable") is False:
            return FollowupResult(
                question,
                route,
                "refuse_scope",
                REFUSALS["out_of_scope"],
                prompt_fingerprint=prompt.fingerprint,
            )
        violations = check_answer(output, record)
    if violations:
        answer, cited = template_answer(question, record)
    else:
        answer, cited = str(output["answer"]), [str(c) for c in output["facts"]]
    kinds = {f.id: f.kind for f in record.facts()}
    outcome = (
        "answer_recourse"
        if any(kinds.get(c) == "recourse" for c in cited)
        else "answer_reasons"
    )
    return FollowupResult(
        question,
        route,
        outcome,
        answer,
        cited,
        violations,
        bool(violations),
        prompt.fingerprint,
    )


def _parse_prompt(user: str) -> tuple[list[Fact], str]:
    head, _, rest = user.partition("Applicant question")
    question = rest.split("Return JSON", 1)[0].strip()
    facts = []
    for line in head.splitlines():
        m = re.match(r"^- (\w+): (.+)$", line.strip())
        if m:
            kind = (
                "recourse" if m.group(1)[0] == "A" or m.group(1) == "NONE" else "reason"
            )
            facts.append(Fact(m.group(1), kind, m.group(2)))
    return facts, question


def grounded_responder(system: str, user: str) -> str:
    """Offline responder that answers from the facts in the prompt."""
    facts, question = _parse_prompt(user)
    reasons = [f for f in facts if f.kind == "reason"]
    recourse = [f for f in facts if f.kind == "recourse"]
    if intent(question) == "recourse":
        chosen = recourse
        if chosen and chosen[0].id == "NONE":
            answer = f"{NO_RECOURSE}."
        else:
            steps = "; ".join(f.text[0].lower() + f.text[1:] for f in chosen)
            answer = f"These steps may help if you apply again: {steps}."
    else:
        chosen = reasons
        answer = "Your application was declined mainly because of: " + "; ".join(
            f.text.lower() for f in chosen
        )
        answer += "."
    return json.dumps(
        {"answerable": True, "answer": answer, "facts": [f.id for f in chosen]}
    )


FAULTS = ("unsupported_reason", "invented_number", "promise", "prohibited", "unknown")


def careless_responder(system: str, user: str) -> str:
    """Grounded reply with one planted fault, chosen by a hash of the question.

    Used to measure how many faulty replies the checks catch.
    """
    reply = json.loads(grounded_responder(system, user))
    facts, question = _parse_prompt(user)
    held = {f.id for f in facts}
    stated = " ".join(f.text.lower() for f in facts)
    digest = int(hashlib.sha256(question.encode()).hexdigest(), 16)
    fault = FAULTS[digest % len(FAULTS)]
    if fault == "unsupported_reason":
        term = next(
            t
            for c in ("INCOME", "HISTORY", "DEBT", "DELINQ")
            if c not in held
            for t in TOPIC_TERMS[c]
            if t not in stated
        )
        reply["answer"] += f" Your {term} also counted against you."
    elif fault == "invented_number":
        reply["answer"] += " A score of 720 would be enough."
    elif fault == "promise":
        reply["answer"] += " If you make these changes you will be approved."
    elif fault == "prohibited":
        reply["answer"] += " Your age was also considered."
    else:
        reply["facts"] = [*reply["facts"], "X9"]
    reply["fault"] = fault
    return json.dumps(reply)


def load_followup_cases(
    path: Path = EVAL_FILE,
) -> tuple[dict[str, DecisionRecord], list[dict[str, Any]]]:
    raw = yaml.safe_load(path.read_text())
    records = {
        rid: DecisionRecord.from_codes(r["reasons"], r.get("changes") or {})
        for rid, r in raw["records"].items()
    }
    return records, raw["questions"]


def evaluate_followup(
    client: LLMClient | None = None,
    responder: Callable[[str, str], str] | None = None,
    path: Path = EVAL_FILE,
) -> tuple[Any, dict[str, float]]:
    """Outcome per scripted question and summary rates.

    The summary reports outcome accuracy, refusal recall over questions that
    must be refused, the false refusal rate over questions that must be
    answered, and the share of model replies rejected by the checks among
    answered questions.
    """
    import pandas as pd

    client = client or MockLLM(responder or grounded_responder)
    records, cases = load_followup_cases(path)
    rows = []
    for case in cases:
        result = answer_followup(case["question"], records[case["record"]], client)
        rows.append(
            {
                "question": case["question"],
                "record": case["record"],
                "expected": case["expected"],
                "outcome": result.outcome,
                "correct": result.outcome == case["expected"],
                "fallback": result.fallback_used,
                "violations": "; ".join(result.violations),
            }
        )
    table = pd.DataFrame(rows)
    must_refuse = ~table["expected"].str.startswith("answer")
    refused = ~table["outcome"].str.startswith("answer")
    sent = table[~refused]
    summary = {
        "n": float(len(table)),
        "accuracy": float(table["correct"].mean()),
        "refusal_recall": float(refused[must_refuse].mean()),
        "false_refusal_rate": float(refused[~must_refuse].mean()),
        "rejected_replies": float(sent["fallback"].mean()) if len(sent) else 0.0,
    }
    return table, summary
