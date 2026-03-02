"""Regression suite for versioned prompts.

Two controls keep prompt changes deliberate and visible:

* a lock file, ``prompts/prompts.lock.json``, records the template
  fingerprint of every prompt version. A released version is immutable: a
  changed template under a locked version fails the check and must be saved
  as a new version instead. New versions are added to the lock explicitly,
  and a new version identical to an earlier one is rejected;
* snapshots, one per prompt version under ``prompts/snapshots``, store the
  rendered system and user messages for fixed inputs and the reply of the
  offline responder for that task. Inputs are formatted by the same helpers
  the tasks use, so a change in formatting code changes the snapshot even
  when no template file changed. Differences are reported as unified diffs.

Snapshots describe the offline pipeline, not a provider. They catch
accidental changes to what is sent; whether a deliberate change is better is
decided by :mod:`credit_risk.llm.prompt_report`.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from credit_risk.llm.client import MockLLM
from credit_risk.llm.prompts import PROMPT_DIR, PromptTemplate

LOCK_FILE = "prompts.lock.json"
SNAPSHOT_DIR = "snapshots"
SNAPSHOT_FIELDS = ("system", "user", "output")
Responder = Callable[[str, str], str]


def read_templates(prompt_dir: Path = PROMPT_DIR) -> list[PromptTemplate]:
    """Every prompt version in a directory, sorted by name and version."""
    out = []
    for path in sorted(prompt_dir.glob("*_v*.yaml")):
        raw = yaml.safe_load(path.read_text())
        out.append(
            PromptTemplate(
                raw["name"],
                int(raw["version"]),
                raw["system"],
                raw["user"],
                raw.get("status", "production"),
            )
        )
    return sorted(out, key=lambda p: (p.name, p.version))


def read_lock(prompt_dir: Path = PROMPT_DIR) -> dict[str, dict[str, str]]:
    path = prompt_dir / LOCK_FILE
    return json.loads(path.read_text()) if path.exists() else {}


@dataclass(frozen=True)
class LockFinding:
    name: str
    version: int
    kind: str
    detail: str


def check_lock(
    templates: list[PromptTemplate], lock: dict[str, dict[str, str]]
) -> list[LockFinding]:
    """Differences between the templates and the lock file.

    Kinds are ``changed`` (template edited under a locked version),
    ``unlocked`` (version not yet in the lock), ``duplicate`` (same text as an
    earlier version) and ``missing`` (locked version without a file).
    """
    findings = []
    seen: dict[tuple[str, str], int] = {}
    present = set()
    for t in templates:
        present.add((t.name, str(t.version)))
        locked = lock.get(t.name, {}).get(str(t.version))
        if locked is None:
            findings.append(LockFinding(t.name, t.version, "unlocked", t.fingerprint))
        elif locked != t.fingerprint:
            findings.append(
                LockFinding(
                    t.name,
                    t.version,
                    "changed",
                    f"locked {locked}, now {t.fingerprint}: save the change as "
                    f"version {_next_version(t.name, templates)}",
                )
            )
        earlier = seen.get((t.name, t.fingerprint))
        if earlier is not None:
            findings.append(
                LockFinding(t.name, t.version, "duplicate", f"same text as v{earlier}")
            )
        seen.setdefault((t.name, t.fingerprint), t.version)
    for name, versions in lock.items():
        for version in versions:
            if (name, version) not in present:
                findings.append(
                    LockFinding(name, int(version), "missing", "locked, no file")
                )
    return findings


def _next_version(name: str, templates: list[PromptTemplate]) -> int:
    return max(t.version for t in templates if t.name == name) + 1


def update_lock(prompt_dir: Path = PROMPT_DIR) -> list[str]:
    """Add unlocked versions to the lock; never rewrite a locked entry.

    Raises ``ValueError`` if any version is changed or duplicated, since
    those must be fixed in the prompt files.
    """
    templates = read_templates(prompt_dir)
    lock = read_lock(prompt_dir)
    findings = check_lock(templates, lock)
    blocking = [f for f in findings if f.kind in ("changed", "duplicate")]
    if blocking:
        raise ValueError(
            "; ".join(f"{f.name} v{f.version} {f.kind}: {f.detail}" for f in blocking)
        )
    added = []
    for f in findings:
        if f.kind == "unlocked":
            lock.setdefault(f.name, {})[str(f.version)] = f.detail
            added.append(f"{f.name} v{f.version}")
    ordered = {
        n: dict(sorted(v.items(), key=lambda kv: int(kv[0])))
        for n, v in sorted(lock.items())
    }
    (prompt_dir / LOCK_FILE).write_text(json.dumps(ordered, indent=2) + "\n")
    return added


def regression_inputs() -> dict[str, dict[str, str]]:
    """Fixed values for the variables of every prompt.

    Values are produced by the helpers the tasks use to format their inputs.
    """
    from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
    from credit_risk.llm import transactions
    from credit_risk.llm.commentary import render_tables
    from credit_risk.llm.complaints import category_list
    from credit_risk.llm.extraction import field_list
    from credit_risk.llm.followup import DecisionRecord, format_facts
    from credit_risk.llm.policy_diff import format_changes, structural_diff
    from credit_risk.llm.retrieval import load_policy_corpus
    from credit_risk.llm.translation import template_notice_es

    codes = ["DELINQ", "UTIL"]
    reasons = "\n".join(f"- {c}: {REASON_TEXT[c]}" for c in codes)
    corpus = [c for c in load_policy_corpus() if "utilization" in c.text.lower()][:3]
    policy = "\n".join(f"[{c.id}] {c.title}: {c.text}" for c in corpus)
    notice = {
        "summary": "We are unable to approve your application at this time.",
        "reasons": [{"code": c, "statement": f"{REASON_TEXT[c]}."} for c in codes],
        "next_steps": "You may request the reasons for this decision in writing.",
    }
    other = {**notice, "summary": "Your application was declined."}
    spanish = template_notice_es([ReasonCode(c, REASON_TEXT[c], 1.0) for c in codes])
    drift = pd.DataFrame(
        {
            "feature": ["rev_util", "age", "score"],
            "psi": [0.2731, 0.0123, 0.0874],
            "reference_mean": [0.3521, 51.2, 0.2014],
            "current_mean": [0.4402, 50.9, 0.2291],
        }
    )
    coefs = pd.DataFrame(
        {"feature": ["late_severity", "age"], "coefficient": [0.9404, -0.45]}
    )
    application = (
        "I am 34 years old and earn $4,200 a month. My credit cards are about "
        "45% used and I was 30 days late twice last year. I have two children."
    )
    return {
        "adverse_action": {"decision": "decline", "reasons": reasons},
        "analyst_assistant": {
            "tools": "- score_applicant: PD and decision for an applicant id",
            "question": "What is the PD of applicant A0012?",
            "transcript": "none",
        },
        "application_extraction": {
            "fields": field_list(),
            "text": application,
        },
        "followup_answer": {
            "facts": format_facts(
                DecisionRecord.from_codes(codes, {"rev_util": (0.82, 0.45)})
            ),
            "question": "What can I do to get approved next time?",
        },
        "complaint_classification": {
            "categories": category_list(),
            "text": (
                "I applied for a personal loan last month. The denial notice "
                "did not list any specific reason for the decision."
            ),
        },
        "transaction_categories": {
            "categories": transactions.category_list(),
            "transactions": transactions.format_transactions(
                [2100.0, -950.0, -64.2],
                [
                    "ACH CREDIT 4821 HARBOR CLINIC PAYROLL",
                    "P2P TO R NOVAK 2231",
                    "POS 7718 GREENLEAF MARKET",
                ],
            ),
        },
        "claim_judge": {
            "claim": "Utilization above 90% is referred to an analyst.",
            "policy": policy,
        },
        "json_repair": {
            "request": "Return the notice as JSON.",
            "reply": '  {"summary": "Declined"',
            "errors": "- $: parse: unterminated object",
            "schema": '{"type":"object","required":["summary"]}',
        },
        "model_card_section": {
            "section": "Main drivers",
            "guidance": "The inputs with the largest standardized coefficients.",
            "tables": render_tables({"coefficients": coefs}),
        },
        "monitoring_commentary": {
            "alerts": "rev_util",
            "tables": render_tables({"drift": drift}),
        },
        "notice_judge": {"codes": ", ".join(codes), "notice": json.dumps(notice)},
        "notice_translation": {
            "codes": ", ".join(codes),
            "notice": json.dumps(notice, ensure_ascii=False),
        },
        "notice_back_translation": {
            "notice": json.dumps(spanish, ensure_ascii=False),
        },
        "notice_pairwise": {
            "codes": ", ".join(codes),
            "first": json.dumps(notice),
            "second": json.dumps(other),
        },
        "policy_change_summary": {
            "changes": format_changes(
                structural_diff(
                    "## POL-5 Debt burden\nThe debt ratio should not exceed 0.43.",
                    "## POL-5 Debt burden\nThe debt ratio should not exceed 0.40. "
                    "Exceptions need a compensating factor.",
                )
            ),
        },
        "policy_qa": {
            "question": "When is high utilization referred to an analyst?",
            "policy": policy,
        },
        "underwriter_summary": {
            "pd": "0.412",
            "decision": "decline",
            "reasons": "; ".join(f"{c} ({REASON_TEXT[c]})" for c in codes),
            "policy": policy,
        },
    }


def responders() -> dict[str, tuple[str, Responder]]:
    """Offline responder per task; others use the hash-tagged mock reply."""
    from credit_risk.llm.complaints import keyword_responder
    from credit_risk.llm.extraction_baseline import rule_based_responder
    from credit_risk.llm.followup import grounded_responder
    from credit_risk.llm.judge import rule_judge_responder
    from credit_risk.llm.policy_diff import faithful_responder
    from credit_risk.llm.policy_qa import extractive_responder
    from credit_risk.llm.prompt_report import echo_notice_responder
    from credit_risk.llm.transactions import keyword_responder as transaction_responder
    from credit_risk.llm.translation import glossary_responder

    judge = rule_judge_responder()
    return {
        "adverse_action": ("echo_notice", echo_notice_responder),
        "application_extraction": ("rule_based_extraction", rule_based_responder),
        "complaint_classification": ("keyword_rules", keyword_responder),
        "transaction_categories": ("keyword_rules", transaction_responder),
        "followup_answer": ("grounded", grounded_responder),
        "notice_judge": ("rule_judge", judge),
        "notice_pairwise": ("rule_judge", judge),
        "policy_qa": ("extractive", extractive_responder()),
        "policy_change_summary": ("faithful", faithful_responder),
        "notice_translation": ("glossary", glossary_responder),
        "notice_back_translation": ("glossary", glossary_responder),
    }


def snapshot(template: PromptTemplate) -> dict[str, object]:
    """Rendered messages and offline reply for one prompt version."""
    values = regression_inputs()[template.name]
    system, user = template.render(**values)
    label, responder = responders().get(template.name, ("mock", None))
    reply = MockLLM(responder).complete(system, user, json_mode=True).text
    return {
        "name": template.name,
        "version": template.version,
        "fingerprint": template.fingerprint,
        "responder": label,
        "system": system,
        "user": user,
        "output": reply,
    }


def _snapshot_path(snapshot_dir: Path, name: str, version: int) -> Path:
    return snapshot_dir / f"{name}_v{version}.json"


def diff_snapshots(
    prompt_dir: Path = PROMPT_DIR, snapshot_dir: Path | None = None
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Status of every prompt version against its stored snapshot.

    Returns a table with one row per version and the unified diff of each
    changed version, keyed by ``<name>_v<version>``.
    """
    snapshot_dir = snapshot_dir or prompt_dir / SNAPSHOT_DIR
    rows, diffs = [], {}
    templates = read_templates(prompt_dir)
    for t in templates:
        key = f"{t.name}_v{t.version}"
        current = snapshot(t)
        path = _snapshot_path(snapshot_dir, t.name, t.version)
        if not path.exists():
            rows.append({"prompt": key, "status": "new", "changed": ""})
            continue
        stored = json.loads(path.read_text())
        changed = [f for f in SNAPSHOT_FIELDS if stored.get(f) != current[f]]
        if changed:
            diffs[key] = "".join(
                "".join(
                    difflib.unified_diff(
                        str(stored.get(f, "")).splitlines(keepends=True),
                        str(current[f]).splitlines(keepends=True),
                        fromfile=f"{key}/{f} (stored)",
                        tofile=f"{key}/{f} (current)",
                    )
                )
                + "\n"
                for f in changed
            )
        rows.append(
            {
                "prompt": key,
                "status": "changed" if changed else "unchanged",
                "changed": ", ".join(changed),
            }
        )
    known = {f"{t.name}_v{t.version}" for t in templates}
    for path in sorted(snapshot_dir.glob("*.json")):
        if path.stem not in known:
            rows.append({"prompt": path.stem, "status": "orphaned", "changed": ""})
    return pd.DataFrame(rows), diffs


def write_snapshots(
    prompt_dir: Path = PROMPT_DIR, snapshot_dir: Path | None = None
) -> int:
    """Write the current snapshot of every prompt version."""
    snapshot_dir = snapshot_dir or prompt_dir / SNAPSHOT_DIR
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    templates = read_templates(prompt_dir)
    for t in templates:
        path = _snapshot_path(snapshot_dir, t.name, t.version)
        path.write_text(json.dumps(snapshot(t), indent=2, ensure_ascii=False) + "\n")
    return len(templates)
