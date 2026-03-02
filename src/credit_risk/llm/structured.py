"""Schema-validated structured outputs with a bounded repair loop.

Every task that asks a model for JSON declares a schema in ``TASK_SCHEMAS``.
A reply is checked in three steps:

1. parse, after removing a Markdown fence;
2. if parsing fails, salvage the outermost ``{...}`` span, which recovers
   replies wrapped in prose without another call;
3. validate the object against the schema.

A reply that still fails is sent back once per repair round with the list
of violations, up to ``max_repairs`` rounds, so the number of calls per
request is bounded by ``max_repairs + 1``. Only the shape of the output is
repaired. Semantic checks such as grounding of reason codes stay with each
task and are not fed back, since a repair prompt that lists them would teach
the model to satisfy the checker rather than the task.

The validator implements the subset of JSON Schema used by the task schemas:
``type``, ``properties``, ``required``, ``additionalProperties`` (boolean or
schema), ``items``, ``enum``, ``minimum``, ``maximum``, ``minLength``,
``pattern``, ``minItems`` and ``maxItems``. It is also used for records
outside the LLM tasks, such as the model inventory.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from credit_risk.llm.client import LLMClient, LLMResponse
from credit_risk.llm.notices import MAX_REASONS, parse_json
from credit_risk.llm.prompts import load_prompt

Schema = dict[str, Any]

_TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def _string(min_length: int = 1) -> Schema:
    return {"type": "string", "minLength": min_length}


def _strict(properties: dict[str, Schema]) -> Schema:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


TASK_SCHEMAS: dict[str, Schema] = {
    "adverse_action": _strict(
        {
            "summary": _string(),
            "reasons": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_REASONS,
                "items": _strict({"code": _string(), "statement": _string()}),
            },
            "next_steps": _string(),
        }
    ),
    "notice_judge": _strict(
        {
            "verdict": {"type": "string", "enum": ["acceptable", "unacceptable"]},
            "criterion": {
                "type": "string",
                "enum": ["grounding", "compliance", "clarity", "none"],
            },
            "reason": _string(),
        }
    ),
    "notice_pairwise": _strict(
        {"preferred": {"type": "integer", "enum": [1, 2]}, "reason": _string()}
    ),
    "underwriter_summary": _strict(
        {
            "summary": _string(),
            "policy_citations": {"type": "array", "items": _string()},
            "recommendation": {
                "type": "string",
                "enum": ["approve", "decline", "refer"],
            },
        }
    ),
    "policy_qa": _strict(
        {
            "answerable": {"type": "boolean"},
            "answer": _string(0),
            "claims": {
                "type": "array",
                "items": _strict(
                    {
                        "text": _string(),
                        "citations": {"type": "array", "items": _string()},
                    }
                ),
            },
        }
    ),
    "monitoring_commentary": _strict(
        {
            "sentences": {
                "type": "array",
                "minItems": 1,
                "items": _strict(
                    {
                        "text": _string(),
                        "sources": {"type": "array", "items": _string()},
                    }
                ),
            }
        }
    ),
    "model_card_section": _strict(
        {
            "sentences": {
                "type": "array",
                "items": _strict(
                    {
                        "text": _string(),
                        "sources": {"type": "array", "items": _string()},
                    }
                ),
            }
        }
    ),
    "complaint_classification": _strict(
        {
            "category": _string(),
            "evidence": {"type": ["string", "null"]},
        }
    ),
    "transaction_categories": _strict(
        {
            "items": {
                "type": "array",
                "minItems": 1,
                "items": _strict({"id": _string(), "category": _string()}),
            }
        }
    ),
    "application_extraction": _strict(
        {
            "fields": {
                "type": "object",
                "additionalProperties": _strict(
                    {
                        "value": {"type": ["number", "string", "null"]},
                        "evidence": {"type": ["string", "null"]},
                    }
                ),
            }
        }
    ),
}

TASK_SCHEMAS["notice_translation"] = TASK_SCHEMAS["adverse_action"]
TASK_SCHEMAS["notice_back_translation"] = TASK_SCHEMAS["adverse_action"]


@dataclass(frozen=True)
class SchemaError:
    """One violation, located by a JSONPath-like ``path``."""

    path: str
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


def _type_ok(value: Any, expected: str | list[str]) -> bool:
    names = [expected] if isinstance(expected, str) else expected
    return any(_TYPES[name](value) for name in names)


def _enum_ok(value: Any, options: list[Any]) -> bool:
    # Compare types as well as values, so True does not match 1.
    return any(value == o and type(value) is type(o) for o in options)


def validate_schema(value: Any, schema: Schema, path: str = "$") -> list[SchemaError]:
    """All violations of ``schema`` by ``value``; an empty list means valid."""
    if "type" in schema and not _type_ok(value, schema["type"]):
        found = "null" if value is None else type(value).__name__
        return [SchemaError(path, "type", f"expected {schema['type']}, got {found}")]
    errors: list[SchemaError] = []
    if "enum" in schema and not _enum_ok(value, schema["enum"]):
        errors.append(SchemaError(path, "enum", f"{value!r} not in {schema['enum']}"))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(
                SchemaError(path, "range", f"{value} below {schema['minimum']}")
            )
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(
                SchemaError(path, "range", f"{value} above {schema['maximum']}")
            )
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            limit = schema["exclusiveMinimum"]
            errors.append(SchemaError(path, "range", f"{value} not above {limit}"))
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            limit = schema["exclusiveMaximum"]
            errors.append(SchemaError(path, "range", f"{value} not below {limit}"))
    if isinstance(value, str) and len(value.strip()) < schema.get("minLength", 0):
        errors.append(SchemaError(path, "length", "string is empty"))
    if (
        isinstance(value, str)
        and "pattern" in schema
        and re.search(schema["pattern"], value) is None
    ):
        errors.append(
            SchemaError(path, "pattern", f"{value!r} does not match the pattern")
        )
    if isinstance(value, list):
        errors.extend(_validate_array(value, schema, path))
    if isinstance(value, dict):
        errors.extend(_validate_object(value, schema, path))
    return errors


def _validate_array(value: list[Any], schema: Schema, path: str) -> list[SchemaError]:
    errors = []
    if len(value) < schema.get("minItems", 0):
        errors.append(
            SchemaError(path, "length", f"fewer than {schema['minItems']} items")
        )
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        errors.append(
            SchemaError(path, "length", f"more than {schema['maxItems']} items")
        )
    if "items" in schema:
        for i, item in enumerate(value):
            errors.extend(validate_schema(item, schema["items"], f"{path}[{i}]"))
    return errors


def _validate_object(
    value: dict[str, Any], schema: Schema, path: str
) -> list[SchemaError]:
    errors = []
    properties = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in value:
            errors.append(SchemaError(f"{path}.{key}", "required", "missing"))
    extra = schema.get("additionalProperties", True)
    for key, item in value.items():
        child = f"{path}.{key}"
        if key in properties:
            errors.extend(validate_schema(item, properties[key], child))
        elif extra is False:
            errors.append(SchemaError(child, "additional", "not allowed"))
        elif isinstance(extra, dict):
            errors.extend(validate_schema(item, extra, child))
    return errors


def salvage_object(text: str) -> dict[str, Any] | None:
    """The outermost ``{...}`` span of ``text`` if it parses as an object."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def check_reply(
    text: str, schema: Schema
) -> tuple[dict[str, Any] | None, list[SchemaError], bool]:
    """Parse and validate one reply.

    Returns the object (``None`` if it could not be parsed), the violations
    and whether the object had to be salvaged from surrounding text.
    """
    salvaged = False
    try:
        obj: dict[str, Any] | None = parse_json(text)
    except (json.JSONDecodeError, ValueError) as exc:
        obj = salvage_object(text)
        if obj is None:
            return None, [SchemaError("$", "parse", f"invalid JSON: {exc}")], False
        salvaged = True
    return obj, validate_schema(obj, schema), salvaged


@dataclass
class StructuredResult:
    """Outcome of one structured request.

    ``errors`` holds the violations of each reply in order, so
    ``errors[0]`` describes the first reply and ``calls == len(errors)``.
    """

    task: str
    provider: str
    value: dict[str, Any] | None
    errors: list[list[SchemaError]]
    salvaged: bool = False
    responses: list[LLMResponse] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.errors)

    @property
    def valid(self) -> bool:
        return self.value is not None and not self.errors[-1]

    @property
    def outcome(self) -> str:
        """``first_pass``, ``salvaged``, ``repaired`` or ``failed``."""
        if not self.valid:
            return "failed"
        if self.calls > 1:
            return "repaired"
        return "salvaged" if self.salvaged else "first_pass"


def _indent(text: str, prefix: str = "  ") -> str:
    # Indented so that no line of the earlier reply starts a new JSON line.
    return "\n".join(prefix + line for line in text.splitlines()) or prefix


def repair_request(
    request: str,
    reply: str,
    errors: list[SchemaError],
    schema: Schema,
    max_echo: int = 2000,
    version: int | None = None,
) -> str:
    """User message that asks the model to correct a non-conforming reply."""
    prompt = load_prompt("json_repair", version)
    listed = "\n".join(f"- {e}" for e in errors[:20])
    _, user = prompt.render(
        request=request,
        reply=_indent(reply[:max_echo]),
        errors=listed,
        schema=json.dumps(schema, separators=(",", ":")),
    )
    return user


def complete_structured(
    client: LLMClient,
    system: str,
    user: str,
    task: str,
    max_repairs: int = 2,
    max_tokens: int = 512,
    schema: Schema | None = None,
    stats: RepairStats | None = None,
) -> StructuredResult:
    """Request a JSON object for ``task`` and repair it until it conforms.

    Makes at most ``max_repairs + 1`` calls. ``BudgetExceeded`` from a
    budgeted client propagates to the caller, which decides the fallback.
    """
    schema = schema or TASK_SCHEMAS[task]
    result = StructuredResult(task, client.model, None, [])
    message = user
    for round_ in range(max_repairs + 1):
        response = client.complete(
            system, message, temperature=0.0, max_tokens=max_tokens, json_mode=True
        )
        result.responses.append(response)
        obj, errors, salvaged = check_reply(response.text, schema)
        result.errors.append(errors)
        if obj is not None and not errors:
            result.value, result.salvaged = obj, salvaged
            break
        if round_ < max_repairs:
            message = repair_request(user, response.text, errors, schema)
    if stats is not None:
        stats.add(result)
    return result


@dataclass
class RepairStats:
    """Repair statistics across requests, by task and provider."""

    results: list[StructuredResult] = field(default_factory=list)

    def add(self, result: StructuredResult) -> None:
        self.results.append(result)

    def table(self) -> pd.DataFrame:
        """Outcome rates per task and provider.

        ``repair_success`` is the share of requests whose first reply was
        unusable that ended valid; ``calls_per_request`` includes repairs.
        """
        columns = [
            "task",
            "provider",
            "requests",
            "first_pass",
            "salvaged",
            "repaired",
            "failed",
            "repair_success",
            "calls_per_request",
        ]
        rows = []
        groups: dict[tuple[str, str], list[StructuredResult]] = {}
        for r in self.results:
            groups.setdefault((r.task, r.provider), []).append(r)
        for (task, provider), items in sorted(groups.items()):
            n = len(items)
            counts = Counter(r.outcome for r in items)
            needed = counts["repaired"] + counts["failed"]
            rows.append(
                {
                    "task": task,
                    "provider": provider,
                    "requests": n,
                    "first_pass": counts["first_pass"] / n,
                    "salvaged": counts["salvaged"] / n,
                    "repaired": counts["repaired"] / n,
                    "failed": counts["failed"] / n,
                    "repair_success": counts["repaired"] / needed
                    if needed
                    else float("nan"),
                    "calls_per_request": sum(r.calls for r in items) / n,
                }
            )
        return pd.DataFrame(rows, columns=columns)

    def error_kinds(self) -> pd.DataFrame:
        """Counts of violation kinds in first replies, by task and provider."""
        counts: Counter[tuple[str, str, str]] = Counter()
        for r in self.results:
            for kind in {e.kind for e in r.errors[0]}:
                counts[(r.task, r.provider, kind)] += 1
        rows = [
            {"task": t, "provider": p, "kind": k, "requests": n}
            for (t, p, k), n in sorted(counts.items())
        ]
        return pd.DataFrame(rows, columns=["task", "provider", "kind", "requests"])


FAULTS = ("prose", "truncated", "missing_key", "extra_key", "wrong_type")


def inject_fault(text: str, fault: str) -> str:
    """Corrupt a valid JSON object reply in one of the ways in ``FAULTS``."""
    if fault == "prose":
        return f"Here is the requested JSON.\n{text}\nLet me know if you need more."
    if fault == "truncated":
        return text[: max(1, len(text) // 2)]
    obj = json.loads(text)
    key = next(iter(obj))
    if fault == "missing_key":
        obj.pop(key)
    elif fault == "extra_key":
        obj["confidence"] = 0.9
    elif fault == "wrong_type":
        obj[key] = 42 if isinstance(obj[key], str) else "see above"
    else:
        raise ValueError(f"unknown fault '{fault}'")
    return json.dumps(obj)


class FaultInjectingLLM:
    """Client wrapper that corrupts each reply with probability ``rate``.

    Faults are drawn uniformly from ``faults`` and calls are corrupted
    independently, so a repair can fail again. Used to test the repair loop
    and its statistics offline; the rates it produces describe the simulated
    faults, not any real provider.
    """

    def __init__(
        self,
        client: LLMClient,
        rate: float,
        faults: tuple[str, ...] = FAULTS,
        seed: int = 0,
    ) -> None:
        if not 0.0 <= rate <= 1.0:
            raise ValueError("rate must lie in [0, 1]")
        self.client = client
        self.model = f"{client.model}+faults{rate:g}"
        self.rate = rate
        self.faults = faults
        self._rng = random.Random(seed)

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> LLMResponse:
        response = self.client.complete(
            system,
            user,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        if self._rng.random() >= self.rate:
            return response
        text = inject_fault(response.text, self._rng.choice(self.faults))
        return LLMResponse(
            text,
            self.model,
            response.prompt_tokens,
            response.completion_tokens,
            response.latency_s,
        )


def expected_failure_rate(rate: float, max_repairs: int, salvageable: float) -> float:
    """Failure probability under independent faults.

    A call is unusable with probability ``q = rate * (1 - salvageable)``, and
    a request fails only if all ``max_repairs + 1`` calls are unusable.
    """
    return (rate * (1.0 - salvageable)) ** (max_repairs + 1)


def repair_study(
    clients: dict[str, LLMClient],
    requests: dict[str, list[tuple[str, str]]],
    max_repairs: int = 2,
) -> RepairStats:
    """Run every task's requests through every client.

    ``clients`` maps a task to the client that answers it, since offline
    responders are task-specific; ``requests`` maps a task to rendered
    ``(system, user)`` pairs.
    """
    stats = RepairStats()
    for task, pairs in requests.items():
        for system, user in pairs:
            complete_structured(
                clients[task], system, user, task, max_repairs, stats=stats
            )
    return stats


def notice_requests(version: int | None = None) -> list[tuple[str, str]]:
    """Rendered notice prompts for the notice evaluation cases."""
    from credit_risk.llm.evaluation import load_notice_cases

    prompt = load_prompt("adverse_action", version)
    out = []
    for reasons in load_notice_cases():
        listed = "\n".join(f"- {r.code}: {r.description}" for r in reasons)
        out.append(prompt.render(decision="decline", reasons=listed))
    return out


def judge_requests(version: int | None = None) -> list[tuple[str, str]]:
    """Rendered judge prompts for the labeled adversarial drafts."""
    from credit_risk.llm.judge import labeled_notices

    prompt = load_prompt("notice_judge", version)
    return [
        prompt.render(codes=", ".join(case["codes"]), notice=json.dumps(case["notice"]))
        for case in labeled_notices()
    ]


def describe(stats: RepairStats) -> str:
    """One line per task and provider for console output."""
    lines = []
    for row in stats.table().itertuples(index=False):
        lines.append(
            f"{row.task} [{row.provider}]: {row.requests} requests, "
            f"{row.failed:.3f} failed after repair, "
            f"{row.calls_per_request:.2f} calls per request"
        )
    return "\n".join(lines)
