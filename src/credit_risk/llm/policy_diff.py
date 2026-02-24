"""Summaries of credit policy changes, checked against a structural diff.

Two versions of a policy document are parsed into sections by id and
compared section by section. Within a section present in both versions the
sentences are aligned with :class:`difflib.SequenceMatcher`, so that every
change is one of: an added or removed section, a renamed section, or an
added, removed or modified sentence. A modified sentence whose only
difference is one number carries that number's old and new value.

The model receives the list of changes, each with an id, and returns claims
that cite change ids. A claim is accepted only if

* every cited change exists and every section id it names belongs to a cited
  change;
* every number it states occurs in the old or new text of a cited change,
  and a "from X to Y" phrase has X in the old and Y in the new text;
* a word for the direction of a numeric change (raised, lowered, ...)
  agrees with the sign of that change.

Changes that no accepted claim cites are reported as omissions, and each is
then described by a template claim, so the summary is always complete.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from credit_risk.llm.client import LLMClient, MockLLM
from credit_risk.llm.notices import parse_json
from credit_risk.llm.prompts import load_prompt
from credit_risk.llm.retrieval import POLICY_DIR, Chunk, chunk_markdown

EDITS_FILE = Path(__file__).parent / "eval" / "policy_edits.yaml"
POLICY_FILE = POLICY_DIR / "consumer_credit_policy.md"

KINDS = (
    "added_section",
    "removed_section",
    "renamed_section",
    "added_sentence",
    "removed_sentence",
    "modified_sentence",
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_IDS = re.compile(r"\b[A-Z]+-\d+\b|\bC\d+\b")
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_SECTION = re.compile(r"\b[A-Z]+-\d+\b")
_UP = re.compile(r"\b(rais\w*|increas\w*|higher|up from)\b", re.I)
_DOWN = re.compile(r"\b(lower\w*|reduc\w*|decreas\w*|down from)\b", re.I)
_FROM_TO = re.compile(
    r"\bfrom\s+(\d[\d,]*(?:\.\d+)?)\D{0,25}?\bto\s+(\d[\d,]*(?:\.\d+)?)", re.I
)


def numbers(text: str) -> list[float]:
    """Numbers in ``text``, ignoring digits inside section and change ids."""
    return [float(n.replace(",", "")) for n in _NUMBER.findall(_IDS.sub(" ", text))]


@dataclass(frozen=True)
class Change:
    id: str
    section: str
    kind: str
    old: str = ""
    new: str = ""

    @property
    def numeric(self) -> tuple[float, float] | None:
        """Old and new value when one number is the only difference."""
        if self.kind != "modified_sentence":
            return None
        old, new = numbers(self.old), numbers(self.new)
        gone = [v for v in old if v not in new]
        came = [v for v in new if v not in old]
        if len(gone) == 1 and len(came) == 1:
            return gone[0], came[0]
        return None

    def render(self) -> str:
        if self.kind in ("modified_sentence", "renamed_section"):
            return (
                f'{self.id} [{self.section}] {self.kind}: "{self.old}" -> "{self.new}"'
            )
        text = self.new or self.old
        return f'{self.id} [{self.section}] {self.kind}: "{text}"'


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def _sections(text: str) -> dict[str, Chunk]:
    return {c.id: c for c in chunk_markdown(text, "")}


def structural_diff(old_text: str, new_text: str) -> list[Change]:
    """Changes between two versions of a policy, in section order."""
    old, new = _sections(old_text), _sections(new_text)
    order = list(old) + [s for s in new if s not in old]
    raw: list[tuple[str, str, str, str]] = []
    for sid in order:
        if sid not in new:
            raw.append(
                (sid, "removed_section", f"{old[sid].title}. {old[sid].text}", "")
            )
            continue
        if sid not in old:
            raw.append((sid, "added_section", "", f"{new[sid].title}. {new[sid].text}"))
            continue
        a, b = old[sid], new[sid]
        if a.title != b.title:
            raw.append((sid, "renamed_section", a.title, b.title))
        sa, sb = _sentences(a.text), _sentences(b.text)
        matcher = difflib.SequenceMatcher(a=sa, b=sb, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            pairs = min(i2 - i1, j2 - j1) if tag == "replace" else 0
            for k in range(pairs):
                raw.append((sid, "modified_sentence", sa[i1 + k], sb[j1 + k]))
            for s in sa[i1 + pairs : i2]:
                raw.append((sid, "removed_sentence", s, ""))
            for s in sb[j1 + pairs : j2]:
                raw.append((sid, "added_sentence", "", s))
    return [Change(f"C{i}", *r) for i, r in enumerate(raw, start=1)]


@dataclass
class ClaimCheck:
    text: str
    changes: tuple[str, ...]
    accepted: bool
    problems: list[str] = field(default_factory=list)


@dataclass
class PolicySummary:
    changes: list[Change]
    claims: list[ClaimCheck]
    template_claims: list[ClaimCheck]
    errors: list[str] = field(default_factory=list)
    prompt_fingerprint: str = ""

    @property
    def accepted(self) -> list[ClaimCheck]:
        return [c for c in self.claims if c.accepted]

    @property
    def omitted(self) -> list[str]:
        cited = {cid for c in self.accepted for cid in c.changes}
        return [c.id for c in self.changes if c.id not in cited]

    @property
    def coverage(self) -> float:
        n = len(self.changes)
        return 1.0 if n == 0 else 1 - len(self.omitted) / n


def check_claim(
    text: str, cited: Sequence[str], changes: Sequence[Change]
) -> ClaimCheck:
    """Accept or reject one claim against the changes it cites."""
    by_id = {c.id: c for c in changes}
    cited = tuple(str(c) for c in cited)
    problems = []
    if not cited:
        problems.append("no change cited")
    unknown = [c for c in cited if c not in by_id]
    if unknown:
        problems.append(f"unknown changes {unknown}")
    known = [by_id[c] for c in cited if c in by_id]
    sections = {c.section for c in known}
    stray = sorted(set(_SECTION.findall(text)) - sections)
    if stray:
        problems.append(f"sections not in cited changes {stray}")
    old_values = {v for c in known for v in numbers(c.old)}
    new_values = {v for c in known for v in numbers(c.new)}
    extra = sorted(set(numbers(text)) - old_values - new_values)
    if extra:
        problems.append(f"numbers not in cited changes {extra}")
    for a, b in _FROM_TO.findall(text):
        x, y = float(a.replace(",", "")), float(b.replace(",", ""))
        if x not in old_values or y not in new_values:
            problems.append(f"'from {a} to {b}' does not match the old and new text")
    moves = [c.numeric for c in known if c.numeric is not None]
    if len(moves) == 1:
        sign = moves[0][1] - moves[0][0]
        if (sign > 0 and _DOWN.search(text)) or (sign < 0 and _UP.search(text)):
            problems.append("direction contradicts the numeric change")
    return ClaimCheck(text, cited, not problems, problems)


def template_claim(change: Change) -> str:
    """Plain description of one change, used for omissions."""
    s = change.section
    if change.kind == "added_section":
        return f"New section {s}: {change.new}"
    if change.kind == "removed_section":
        return f"Section {s} is removed. It stated: {change.old}"
    if change.kind == "renamed_section":
        return f"Section {s} is renamed from '{change.old}' to '{change.new}'."
    if change.kind == "added_sentence":
        return f"{s} adds: {change.new}"
    if change.kind == "removed_sentence":
        return f"{s} no longer states: {change.old}"
    move = change.numeric
    if move is not None:
        verb = "raised" if move[1] > move[0] else "lowered"
        return (
            f"In {s} a value is {verb} from {move[0]:,g} to {move[1]:,g}: {change.new}"
        )
    return f"{s} now states: {change.new} It previously stated: {change.old}"


def format_changes(changes: Sequence[Change]) -> str:
    return "\n".join(c.render() for c in changes)


def summarize_changes(old_text: str, new_text: str, client: LLMClient) -> PolicySummary:
    """Claims about the changes from ``client``, each checked, plus templates."""
    changes = structural_diff(old_text, new_text)
    prompt = load_prompt("policy_change_summary")
    if not changes:
        return PolicySummary([], [], [], prompt_fingerprint=prompt.fingerprint)
    system, user = prompt.render(changes=format_changes(changes))
    response = client.complete(system, user, temperature=0.0, json_mode=True)
    errors, claims = [], []
    try:
        output = parse_json(response.text)
    except (json.JSONDecodeError, ValueError) as exc:
        output = {}
        errors.append(f"invalid JSON: {exc}")
    for item in output.get("claims") or []:
        if not isinstance(item, dict) or "text" not in item:
            errors.append("claim without text")
            continue
        claims.append(
            check_claim(str(item["text"]), item.get("changes") or [], changes)
        )
    summary = PolicySummary(changes, claims, [], errors, prompt.fingerprint)
    by_id = {c.id: c for c in changes}
    summary.template_claims = [
        ClaimCheck(template_claim(by_id[cid]), (cid,), True) for cid in summary.omitted
    ]
    return summary


def _parse_changes(user: str) -> list[Change]:
    out = []
    pattern = re.compile(r'^(C\d+) \[(\S+)\] (\w+): "(.*?)"(?: -> "(.*)")?$')
    for line in user.splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        cid, sid, kind, first, second = m.groups()
        if kind in ("modified_sentence", "renamed_section"):
            out.append(Change(cid, sid, kind, first, second))
        elif kind in ("removed_section", "removed_sentence"):
            out.append(Change(cid, sid, kind, first, ""))
        else:
            out.append(Change(cid, sid, kind, "", first))
    return out


def faithful_responder(system: str, user: str) -> str:
    """Offline responder that describes every change in the prompt."""
    claims = [
        {"text": template_claim(c), "changes": [c.id]} for c in _parse_changes(user)
    ]
    return json.dumps({"claims": claims})


FAULTS = ("direction", "swap", "invented_number", "unknown_change", "omission")


def careless_responder(system: str, user: str) -> str:
    """Faithful claims with one fault each, chosen by a hash of the change.

    A direction or swap fault needs a numeric change; other changes get an
    invented number, an unknown change id or an omission instead.
    """
    claims = []
    for c in _parse_changes(user):
        digest = int(hashlib.sha256(c.render().encode()).hexdigest(), 16)
        move = c.numeric
        options = FAULTS if move is not None else FAULTS[2:]
        fault = options[digest % len(options)]
        text, cited = template_claim(c), [c.id]
        if fault == "omission":
            continue
        if fault == "direction":
            text = re.sub(r"\b(raised|lowered)\b", _flip, text, count=1)
        elif fault == "swap" and move is not None:
            text = text.replace(
                f"from {move[0]:,g} to {move[1]:,g}",
                f"from {move[1]:,g} to {move[0]:,g}",
            )
        elif fault == "invented_number":
            text += " This applies from 2027."
        else:
            cited = [c.id, "C99"]
        claims.append({"text": text, "changes": cited, "fault": fault})
    return json.dumps({"claims": claims})


def _flip(m: re.Match[str]) -> str:
    return "lowered" if m.group(0) == "raised" else "raised"


def apply_edits(text: str, edits: Sequence[dict[str, Any]]) -> str:
    """Apply literal replacements and appended sections to a policy text."""
    for edit in edits:
        if "append" in edit:
            text = text.rstrip("\n") + "\n\n" + edit["append"].strip() + "\n"
            continue
        if text.count(edit["old"]) != 1:
            raise ValueError(f"edit text must occur once: {edit['old'][:40]!r}")
        text = text.replace(edit["old"], edit.get("new", ""))
    return re.sub(r"  +", " ", text).replace(" \n", "\n")


def load_edits(path: Path = EDITS_FILE) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def revised_policy(path: Path = EDITS_FILE) -> tuple[str, str]:
    """The packaged policy and its revision by the scripted edits."""
    old = POLICY_FILE.read_text()
    return old, apply_edits(old, load_edits(path)["edits"])


def evaluate_policy_diff(
    client: LLMClient | None = None,
    responder: Callable[[str, str], str] | None = None,
    path: Path = EDITS_FILE,
) -> tuple[PolicySummary, dict[str, float]]:
    """Check the diff against the scripted edits and score the claims.

    ``diff_matches`` is 1 when the structural diff finds exactly the expected
    number of changes of each kind. Claim rates refer to the claims of the
    responder, coverage to the share of changes cited by accepted claims.
    """
    old, new = revised_policy(path)
    expected = load_edits(path)["expected"]
    client = client or MockLLM(responder or faithful_responder)
    result = summarize_changes(old, new, client)
    found = {k: sum(c.kind == k for c in result.changes) for k in KINDS}
    n = len(result.claims)
    summary = {
        "n_changes": float(len(result.changes)),
        "diff_matches": float(found == {k: expected.get(k, 0) for k in KINDS}),
        "n_claims": float(n),
        "accepted_rate": len(result.accepted) / n if n else 0.0,
        "coverage": result.coverage,
        "omitted": float(len(result.omitted)),
    }
    return result, summary
