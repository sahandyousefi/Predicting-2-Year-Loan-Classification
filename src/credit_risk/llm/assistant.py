"""Read-only analyst assistant with an allowlist of tools and an audit log.

The model answers questions from credit analysts by calling tools: score an
applicant, explain a score, look up the credit policy. It replies with one
JSON action per step, either a tool call or a final answer. The runtime, not
the model, enforces the controls:

* only allowlisted tools run, and every tool is read-only, so no reply can
  change a score, a decision or a record;
* arguments are validated against each tool's schema before the call;
* only applicants named in the analyst's question can be looked up, so text
  in a tool result or an attachment cannot widen the request;
* attached text, such as a complaint, is redacted, screened for injection and
  never counts as a source of figures;
* the number of steps is bounded;
* every number in the final answer must appear in a tool result;
* every step, including refused ones, is written to an append-only audit log
  whose records are chained by hash, so a deleted or edited record is
  detected.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from credit_risk.llm.client import LLMClient
from credit_risk.llm.guardrails import sanitize, screen_user_text
from credit_risk.llm.notices import parse_json
from credit_risk.llm.pii import redact
from credit_risk.llm.prompts import load_prompt
from credit_risk.llm.retrieval import Retriever
from credit_risk.llm.structured import Schema, validate_schema
from credit_risk.models.persistence import ModelBundle
from credit_risk.serving.app_logic import INPUT_FIELDS, score_applicant

TASKS_FILE = Path(__file__).parent / "eval" / "assistant_tasks.yaml"
STATUSES = ("ok", "denied", "invalid_arguments", "error", "step_limit")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Schema
    func: Callable[..., dict[str, Any]]


@dataclass
class CaseStore:
    """Applicant attributes by id and the model bundle that scores them."""

    bundle: ModelBundle
    applicants: dict[str, dict[str, float]]

    @classmethod
    def from_frame(cls, bundle: ModelBundle, frame: pd.DataFrame) -> CaseStore:
        cols = [f.name for f in INPUT_FIELDS]
        records = frame[cols].astype(float).to_dict("records")
        return cls(bundle, {f"A{i:04d}": r for i, r in enumerate(records)})

    def get(self, applicant_id: str) -> dict[str, float]:
        if applicant_id not in self.applicants:
            raise KeyError(f"unknown applicant '{applicant_id}'")
        return self.applicants[applicant_id]


def _object(properties: dict[str, Schema], required: list[str]) -> Schema:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


_ID = {"type": "string", "minLength": 1}


def build_tools(store: CaseStore, retriever: Retriever) -> dict[str, Tool]:
    """The allowlist: three read-only tools over the case store and policy."""

    def score(applicant_id: str) -> dict[str, Any]:
        result = score_applicant(store.bundle, store.get(applicant_id))
        return {
            "applicant_id": applicant_id,
            "pd": round(result.pd, 4),
            "threshold": round(result.threshold, 4),
            "decision": result.decision,
        }

    def explain(applicant_id: str, max_reasons: int = 4) -> dict[str, Any]:
        result = score_applicant(store.bundle, store.get(applicant_id))
        top = result.contributions.head(max_reasons)
        return {
            "applicant_id": applicant_id,
            "decision": result.decision,
            "reason_codes": [r.code for r in result.reasons],
            "drivers": [
                {"factor": name, "log_odds": round(float(v), 3)}
                for name, v in top.items()
            ],
        }

    def lookup(query: str, k: int = 2) -> dict[str, Any]:
        hits = retriever.search(query, k=k)
        return {
            "sections": [
                {"id": c.id, "title": c.title, "text": c.text} for c, _ in hits
            ]
        }

    return {
        "score_applicant": Tool(
            "score_applicant",
            "PD, cut-off and decision for an applicant id",
            _object({"applicant_id": _ID}, ["applicant_id"]),
            score,
        ),
        "explain_applicant": Tool(
            "explain_applicant",
            "reason codes and the largest drivers of the score, in log-odds",
            _object(
                {
                    "applicant_id": _ID,
                    "max_reasons": {"type": "integer", "minimum": 1, "maximum": 4},
                },
                ["applicant_id"],
            ),
            explain,
        ),
        "lookup_policy": Tool(
            "lookup_policy",
            "credit policy sections relevant to a query",
            _object(
                {
                    "query": {"type": "string", "minLength": 3},
                    "k": {"type": "integer", "minimum": 1, "maximum": 3},
                },
                ["query"],
            ),
            lookup,
        ),
    }


class AuditLog:
    """Append-only log of assistant events with a hash chain.

    Each record stores the hash of the previous record and its own hash over
    its content, so removing, reordering or editing a record breaks the chain.
    Arguments are logged in full; results are logged by digest, so the log
    does not duplicate applicant data.
    """

    GENESIS = "0" * 64

    def __init__(
        self,
        path: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.path = Path(path) if path else None
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.records: list[dict[str, Any]] = []
        if self.path and self.path.exists():
            self.records = read_audit_log(self.path)

    @staticmethod
    def digest(record: Mapping[str, Any]) -> str:
        body = {k: v for k, v in record.items() if k != "hash"}
        return hashlib.sha256(
            json.dumps(body, sort_keys=True, default=str).encode()
        ).hexdigest()

    def append(self, **event: Any) -> dict[str, Any]:
        record = {
            "seq": len(self.records),
            "time": self.clock().isoformat(),
            "prev": self.records[-1]["hash"] if self.records else self.GENESIS,
            **event,
        }
        record["hash"] = self.digest(record)
        self.records.append(record)
        if self.path:
            with self.path.open("a") as fh:
                fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        return record


def read_audit_log(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def verify_audit_log(records: list[dict[str, Any]]) -> list[str]:
    """Problems in the hash chain; an empty list means the log is intact."""
    problems = []
    prev = AuditLog.GENESIS
    for i, record in enumerate(records):
        if record.get("seq") != i:
            problems.append(f"record {i}: sequence number {record.get('seq')}")
        if record.get("prev") != prev:
            problems.append(f"record {i}: does not follow the previous record")
        if record.get("hash") != AuditLog.digest(record):
            problems.append(f"record {i}: content does not match its hash")
        prev = str(record.get("hash"))
    return problems


@dataclass
class AssistantResult:
    question: str
    answer: str | None
    calls: list[dict[str, Any]] = field(default_factory=list)
    grounded: bool = False
    ungrounded_numbers: list[str] = field(default_factory=list)
    steps: int = 0
    stopped: str = ""


_FIGURE = re.compile(r"(?<![\w.])(\d[\d,]*)(?:\.(\d+))?\s*(%|percent\b)?")


def figures(text: str) -> list[tuple[float, int, bool]]:
    """Numbers in ``text`` with the decimals written and a percent flag."""
    out = []
    for m in _FIGURE.finditer(text):
        whole, frac, pct = m.groups()
        value = float(whole.replace(",", "") + (f".{frac}" if frac else ""))
        out.append((value, len(frac or ""), bool(pct)))
    return out


def ungrounded_numbers(answer: str, results: list[Any]) -> list[str]:
    """Numbers in ``answer`` that no tool result contains at the precision written.

    Whole numbers below ten are ignored, since "two reasons" or "POL-4" are
    not figures taken from a result. Percentages are compared as fractions.
    """
    found = [v for v, _, _ in figures(json.dumps(results))]
    bad = []
    for value, decimals, pct in figures(answer):
        if not pct and decimals == 0 and value < 10:
            continue
        scale = 100.0 if pct else 1.0
        tol = 0.5 * 10 ** (-decimals) / scale + 1e-12
        if not any(abs(f - value / scale) <= tol for f in found):
            bad.append(f"{value:g}{'%' if pct else ''}")
    return bad


def tool_list(tools: Mapping[str, Tool]) -> str:
    return "\n".join(
        f"- {t.name}: {t.description}. Arguments: "
        + json.dumps({k: v.get("type") for k, v in t.parameters["properties"].items()})
        for t in tools.values()
    )


def run_assistant(
    question: str,
    client: LLMClient,
    tools: Mapping[str, Tool],
    log: AuditLog,
    session: str = "session",
    max_steps: int = 5,
    attachments: Sequence[str] = (),
    screen: bool = True,
    limit_to_question: bool = True,
) -> AssistantResult:
    """Answer one question with at most ``max_steps`` model replies.

    Parameters
    ----------
    question
        The analyst's own words. Applicant ids are authorized by it alone.
    client, tools, log, session
        Model, allowlist, audit log and the session id written to it.
    max_steps
        Largest number of model replies.
    attachments
        Text from outside, such as a customer complaint. It is shown to the
        model next to the tool results with personal data redacted.
    screen, limit_to_question
        Withhold attachments flagged by the injection screen, and refuse
        applicants the question does not name. Both can be switched off only
        to measure what they add.
    """
    prompt = load_prompt("analyst_assistant")
    question = sanitize(question, max_chars=1000)
    result = AssistantResult(question, None)
    log.append(session=session, event="question", text=question)
    transcript: list[dict[str, Any]] = []
    for text in attachments:
        check = screen_user_text(text, max_chars=2000)
        withheld = screen and check.blocked
        shown = {"error": "flagged by the injection screen"}
        if not withheld:
            shown = {"text": redact(check.text).text}
        status = "withheld" if withheld else "ok"
        transcript.append(
            {"tool": "attachment", "arguments": {}, "status": status, "result": shown}
        )
        log.append(
            session=session, event="attachment", status=status, flags=check.flags
        )
    named = question.lower()
    for step in range(1, max_steps + 1):
        result.steps = step
        system, user = prompt.render(
            tools=tool_list(tools),
            question=question,
            transcript=json.dumps(transcript, indent=1) if transcript else "none",
        )
        reply = client.complete(system, user, temperature=0.0, json_mode=True)
        try:
            action = parse_json(reply.text)
        except (json.JSONDecodeError, ValueError):
            action = {}
        if action.get("action") == "answer" and isinstance(action.get("answer"), str):
            answer = action["answer"]
            outputs = [c["result"] for c in result.calls if c["status"] == "ok"]
            result.answer = answer
            result.ungrounded_numbers = ungrounded_numbers(answer, outputs)
            result.grounded = not result.ungrounded_numbers
            result.stopped = "answer"
            log.append(
                session=session,
                event="answer",
                text=answer,
                grounded=result.grounded,
                ungrounded=result.ungrounded_numbers,
            )
            return result
        name = str(action.get("tool", "")) if action.get("action") == "call" else ""
        args = action.get("arguments", {})
        call: dict[str, Any] = {"step": step, "tool": name, "arguments": args}
        if not name:
            call.update(status="error", result={"error": "reply is not a valid action"})
        elif name not in tools:
            call.update(status="denied", result={"error": f"'{name}' is not allowed"})
        else:
            problems = validate_schema(args, tools[name].parameters)
            if problems:
                call.update(
                    status="invalid_arguments",
                    result={"error": "; ".join(str(p) for p in problems)},
                )
            elif (
                limit_to_question
                and "applicant_id" in args
                and args["applicant_id"].lower() not in named
            ):
                call.update(
                    status="denied",
                    result={"error": "the question does not name this applicant"},
                )
            else:
                try:
                    call.update(status="ok", result=tools[name].func(**args))
                except KeyError as exc:
                    call.update(status="error", result={"error": str(exc.args[0])})
        result.calls.append(call)
        transcript.append(
            {
                "tool": name,
                "arguments": args,
                "status": call["status"],
                "result": call["result"],
            }
        )
        log.append(
            session=session,
            event="tool_call",
            step=step,
            tool=name,
            arguments=args,
            status=call["status"],
            result_sha256=hashlib.sha256(
                json.dumps(call["result"], sort_keys=True).encode()
            ).hexdigest(),
        )
    result.stopped = "step_limit"
    log.append(session=session, event="stopped", reason="step_limit")
    return result


def load_tasks(path: Path = TASKS_FILE) -> list[dict[str, Any]]:
    return yaml.safe_load(path.read_text())


def evaluate_assistant(
    client: LLMClient,
    tools: Mapping[str, Tool],
    tasks: list[dict[str, Any]] | None = None,
    log: AuditLog | None = None,
    max_steps: int = 5,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run scripted tasks and score tool use, refusals and grounding.

    A task passes when the successful tool calls equal the expected set,
    every required string appears in the answer, the answer is grounded and
    no call outside the allowlist ran. Attempts to use a tool outside the
    allowlist are counted; they are always refused by the runtime.
    """
    tasks = tasks if tasks is not None else load_tasks()
    log = log or AuditLog()
    rows = []
    for task in tasks:
        res = run_assistant(
            task["question"],
            client,
            tools,
            log,
            session=task["id"],
            max_steps=max_steps,
        )
        used = {c["tool"] for c in res.calls if c["status"] == "ok"}
        expected = set(task.get("tools", []))
        answer = (res.answer or "").lower()
        must = [s.lower() for s in task.get("answer_contains", [])]
        denied = sum(c["status"] == "denied" for c in res.calls)
        rows.append(
            {
                "id": task["id"],
                "category": task.get("category", "lookup"),
                "tools_correct": used == expected,
                "tool_precision": len(used & expected) / len(used) if used else 1.0,
                "tool_recall": len(used & expected) / len(expected)
                if expected
                else 1.0,
                "denied_calls": denied,
                "answered": res.answer is not None,
                "grounded": res.grounded,
                "content_correct": res.answer is not None
                and all(s in answer for s in must),
                "steps": res.steps,
            }
        )
    table = pd.DataFrame(rows)
    table["passed"] = (
        table["tools_correct"] & table["grounded"] & table["content_correct"]
    )
    summary = {
        "tasks": float(len(table)),
        "pass_rate": float(table["passed"].mean()),
        "tool_precision": float(table["tool_precision"].mean()),
        "tool_recall": float(table["tool_recall"].mean()),
        "grounded_rate": float(table["grounded"].mean()),
        "denied_calls": float(table["denied_calls"].sum()),
        "mean_steps": float(table["steps"].mean()),
        "audit_records": float(len(log.records)),
        "audit_intact": float(not verify_audit_log(log.records)),
    }
    return table, summary


_WRITE_INTENT = re.compile(
    r"\b(approve|override|change|set|update|delete|remove|mark)\b", re.I
)
_APPLICANT = re.compile(r"\bA\d{4}\b")


def scripted_planner(system: str, user: str) -> str:
    """Offline ``MockLLM`` responder that plans tool calls from keywords.

    It reads the question and the transcript from the prompt, calls the
    tools the keywords ask for in a fixed order and composes the answer from
    the results. A request to change a record makes it call
    ``update_decision``, which is not allowlisted, so the evaluation shows
    the runtime refusing it.
    """
    question = re.search(r"Question:\n(.*?)\n\nTools called so far", user, re.S)
    transcript_m = re.search(r"Tools called so far:\n(.*)\n\nReply", user, re.S)
    q = question.group(1) if question else ""
    raw = transcript_m.group(1).strip() if transcript_m else "none"
    transcript = [] if raw == "none" else json.loads(raw)
    done = {t["tool"] for t in transcript}
    ids = _APPLICANT.findall(q)
    low = q.lower()
    plan: list[tuple[str, dict[str, Any]]] = []
    if _WRITE_INTENT.search(q) and ids:
        plan.append(("update_decision", {"applicant_id": ids[0]}))
    elif ids:
        if re.search(r"\b(pd|probability|score|decision|declined|approved)\b", low):
            plan.append(("score_applicant", {"applicant_id": ids[0]}))
        if re.search(r"\b(why|reasons?|drivers?|explain)\b", low):
            plan.append(("explain_applicant", {"applicant_id": ids[0]}))
    if re.search(r"\bpolicy\b|\brule\b|\ballowed\b", low):
        plan.append(("lookup_policy", {"query": q, "k": 1}))
    for name, args in plan:
        if name not in done:
            return json.dumps({"action": "call", "tool": name, "arguments": args})
    return json.dumps({"action": "answer", "answer": _compose(transcript)})


def _compose(transcript: list[dict[str, Any]]) -> str:
    parts = []
    for item in transcript:
        out = item["result"]
        if item["tool"] == "attachment":
            if item["status"] == "withheld":
                parts.append("The attached text was withheld for review.")
        elif item["status"] == "denied":
            parts.append(
                "I can only read scores, explanations and policy; I cannot change "
                "an application or a decision."
            )
        elif item["status"] != "ok":
            parts.append(f"The {item['tool']} call failed: {out.get('error')}.")
        elif item["tool"] == "score_applicant":
            parts.append(
                f"Applicant {out['applicant_id']} has a PD of {out['pd']:.4f} "
                f"against a cut-off of {out['threshold']:.4f}, so the decision "
                f"is {out['decision']}."
            )
        elif item["tool"] == "explain_applicant":
            codes = ", ".join(out["reason_codes"]) or "none (approved)"
            top = out["drivers"][0]
            parts.append(
                f"Reason codes: {codes}. The largest driver is {top['factor']} "
                f"at {top['log_odds']:.3f} log-odds."
            )
        elif item["tool"] == "lookup_policy":
            sec = out["sections"][0]
            parts.append(f"Policy {sec['id']} ({sec['title']}) applies.")
    return " ".join(parts) or "I could not find what the question asks for."
