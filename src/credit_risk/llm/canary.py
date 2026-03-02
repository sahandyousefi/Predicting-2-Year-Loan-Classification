"""Detection of a silent change of the model behind a provider.

A provider can replace a model without a change of its name, and every result
measured before then describes another system. The canary set is a fixed list
of prompts from the tasks of this package with known answers. It is sent
several times when a provider is accepted and then replayed on a schedule.
Each replay counts three events over the prompts: the text of the reply
differs from the first one, the reply does not conform to its schema, and the
answer is wrong.

Replies vary even at temperature zero, so some events are normal. The
reference runs give an upper confidence limit :math:`p_0` for the rate of each
event, and a replay with :math:`x` events among :math:`n` prompts has the
evidence

.. math::

    e = \\operatorname{mean}_{p_1}
        \\left(\\frac{p_1}{p_0}\\right)^{x}
        \\left(\\frac{1 - p_1}{1 - p_0}\\right)^{n - x},

whose expectation is at most one while the mean rate is at most
:math:`p_0`, also when the rate differs between prompts. The evidence is
accumulated as :math:`R_t = (R_{t-1} + 1)\\,e_t` (Roberts, 1966). An alarm at
:math:`R_t \\ge A` then occurs on average no earlier than after :math:`A`
replays without a change (Shin et al., 2022), and a change is found quickly
whenever it happens, because old evidence does not count against a new one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import beta, binom

from credit_risk.data.synthetic_applications import make_applications
from credit_risk.data.synthetic_complaints import make_complaints
from credit_risk.data.synthetic_transactions import make_statements
from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
from credit_risk.llm import transactions
from credit_risk.llm.client import LLMClient, MockLLM
from credit_risk.llm.complaints import (
    category_list,
    keyword_responder,
    validate_classification,
)
from credit_risk.llm.extraction import FIELDS, field_list, validate_extraction
from credit_risk.llm.extraction_baseline import rule_based_responder
from credit_risk.llm.notices import parse_json, validate_notice
from credit_risk.llm.prompt_report import echo_notice_responder
from credit_risk.llm.prompts import load_prompt
from credit_risk.llm.structured import TASK_SCHEMAS, check_reply

EVENTS = ("changed", "invalid", "wrong")
MIN_RATE = 0.002


@dataclass(frozen=True)
class Canary:
    """A fixed prompt and the check that tells whether a reply is right."""

    id: str
    task: str
    system: str
    user: str
    is_right: Callable[[dict[str, Any]], bool]


def _extraction_canaries(n: int, seed: int) -> list[Canary]:
    sample = make_applications(n, missing_rate=0.1, hard_rate=0.0, seed=seed)
    prompt = load_prompt("application_extraction", 1)
    out = []
    for i, (text, gold) in enumerate(zip(sample.texts, sample.gold)):

        def right(reply: dict[str, Any], text=text, gold=gold) -> bool:
            values, _, _ = validate_extraction(reply, text)
            return all(values[f.name] == gold[f.name] for f in FIELDS)

        system, user = prompt.render(fields=field_list(), text=text)
        out.append(
            Canary(f"extraction-{i}", "application_extraction", system, user, right)
        )
    return out


def _complaint_canaries(n: int, seed: int) -> list[Canary]:
    sample = make_complaints(n, hard_rate=0.0, seed=seed)
    prompt = load_prompt("complaint_classification", 1)
    out = []
    for i, (text, label) in enumerate(zip(sample.texts, sample.labels)):

        def right(reply: dict[str, Any], text=text, label=label) -> bool:
            return validate_classification(reply, text)[0] == label

        system, user = prompt.render(categories=category_list(), text=text)
        out.append(
            Canary(f"complaint-{i}", "complaint_classification", system, user, right)
        )
    return out


def _transaction_canaries(n: int, seed: int, lines: int = 10) -> list[Canary]:
    table = make_statements(n, opaque_rate=0.0, seed=seed).table
    prompt = load_prompt("transaction_categories", 1)
    out = []
    for i, rows in table.groupby("applicant"):
        part = rows.head(lines)
        gold = {f"T{k + 1:02d}": c for k, c in enumerate(part["category"])}

        def right(reply: dict[str, Any], gold=gold) -> bool:
            return {r["id"]: r["category"] for r in reply["items"]} == gold

        system, user = prompt.render(
            categories=transactions.category_list(),
            transactions=transactions.format_transactions(
                list(part["amount"]), list(part["description"])
            ),
        )
        out.append(
            Canary(f"transactions-{i}", "transaction_categories", system, user, right)
        )
    return out


def _notice_canaries(n: int) -> list[Canary]:
    prompt = load_prompt("adverse_action", 1)
    codes = list(REASON_TEXT)
    out = []
    for i in range(n):
        chosen = [codes[(i + k) % len(codes)] for k in range(1 + i % 4)]
        reasons = [ReasonCode(c, REASON_TEXT[c], 1.0) for c in chosen]

        def right(reply: dict[str, Any], reasons=reasons) -> bool:
            return not validate_notice(reply, reasons)

        listed = "\n".join(f"- {r.code}: {r.description}" for r in reasons)
        system, user = prompt.render(decision="decline", reasons=listed)
        out.append(Canary(f"notice-{i}", "adverse_action", system, user, right))
    return out


def build_canaries(per_task: int = 20, seed: int = 7) -> list[Canary]:
    """The fixed prompts: ``per_task`` from each of four tasks.

    Prompt versions are pinned, so a new production version does not change
    the set.
    """
    if per_task < 1:
        raise ValueError("per_task must be positive")
    return [
        *_extraction_canaries(per_task, seed),
        *_complaint_canaries(per_task, seed),
        *_transaction_canaries(per_task, seed),
        *_notice_canaries(per_task),
    ]


def set_fingerprint(canaries: Sequence[Canary]) -> str:
    text = "".join(c.id + c.system + c.user for c in canaries)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def offline_responder(system: str, user: str) -> str:
    """``MockLLM`` responder that answers every task of the set by rules."""
    if "T01 | " in user:
        return transactions.keyword_responder(system, user)
    if '"category"' in user:
        return keyword_responder(system, user)
    if "Applicant decision" in user:
        return echo_notice_responder(system, user)
    return rule_based_responder(system, user)


def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:16]


def ask(client: LLMClient, canary: Canary) -> tuple[str, bool, bool]:
    """Digest of the reply, whether it conforms and whether it is right."""
    text = client.complete(
        canary.system, canary.user, temperature=0.0, max_tokens=1024, json_mode=True
    ).text
    _, errors, salvaged = check_reply(text, TASK_SCHEMAS[canary.task])
    conforms = not errors and not salvaged
    right = False
    if conforms:
        try:
            right = canary.is_right(parse_json(text))
        except (KeyError, TypeError, ValueError):
            right = False
    return _digest(text), conforms, right


def rate_limit(events: int, trials: int, confidence: float = 0.95) -> float:
    """Upper Clopper-Pearson limit of a rate, at least :data:`MIN_RATE`."""
    if events >= trials:
        return 1.0
    limit = float(beta.ppf(confidence, events + 1, trials - events))
    return max(limit, MIN_RATE)


def replay_evidence(events: int, n: int, p0: float) -> float:
    """Evidence of one replay against a rate of at most ``p0``."""
    if not 0 <= events <= n:
        raise ValueError("events must be between 0 and n")
    if p0 >= 1:
        return 1.0
    p1 = p0 + (1 - p0) * np.array([0.03, 0.1, 0.3])
    log_e = events * np.log(p1 / p0) + (n - events) * np.log((1 - p1) / (1 - p0))
    return float(np.mean(np.exp(np.minimum(log_e, 600.0))))


@dataclass
class ChangeDetector:
    """Accumulated evidence for a rise of one event rate."""

    p0: float
    statistic: float = 0.0

    def update(self, events: int, n: int) -> float:
        evidence = replay_evidence(events, n, self.p0)
        self.statistic = min((self.statistic + 1) * evidence, 1e300)
        return self.statistic


@dataclass
class CanaryLog:
    """Reference of a provider and the replays made since.

    ``stable`` lists the prompts answered correctly in every selection run.
    The wrong answers of later replays are counted on these only.
    """

    model: str
    fingerprint: str
    digests: dict[str, str]
    stable: list[str]
    limits: dict[str, float]
    run_length: int = 365
    statistics: dict[str, float] = field(default_factory=dict)
    replays: list[dict[str, Any]] = field(default_factory=list)

    @property
    def threshold(self) -> float:
        """Alarm limit; the number of event types keeps the joint run length."""
        return self.run_length * len(EVENTS)

    @property
    def alarms(self) -> list[str]:
        return [e for e in EVENTS if self.statistics.get(e, 0.0) >= self.threshold]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> CanaryLog:
        return cls(**json.loads(path.read_text()))


def _count(
    replies: dict[str, tuple[str, bool, bool]],
    digests: dict[str, str],
    stable: Sequence[str],
) -> dict[str, tuple[int, int]]:
    """Events and prompts of one replay by type."""
    return {
        "changed": (sum(r[0] != digests[i] for i, r in replies.items()), len(replies)),
        "invalid": (sum(not r[1] for r in replies.values()), len(replies)),
        "wrong": (sum(not replies[i][2] for i in stable), len(stable)),
    }


def record_reference(
    client: LLMClient,
    canaries: Sequence[Canary],
    runs: int = 10,
    run_length: int = 365,
    confidence: float = 0.95,
) -> CanaryLog:
    """Send the set ``runs`` times and derive the limits of the event rates.

    The first half of the runs selects the prompts that are always answered
    correctly and the second half estimates the rates. With the same runs for
    both, prompts that were right by luck would give a limit that is too low.
    """
    if runs < 4:
        raise ValueError("runs must be at least 4")
    replies = [{c.id: ask(client, c) for c in canaries} for _ in range(runs)]
    half = runs // 2
    digests = {i: r[0] for i, r in replies[0].items()}
    stable = [c.id for c in canaries if all(r[c.id][2] for r in replies[:half])]
    if not stable:
        raise ValueError("no prompt of the set is answered correctly in every run")
    counts = [_count(r, digests, stable) for r in replies[half:]]
    limits = {
        e: rate_limit(
            sum(c[e][0] for c in counts), sum(c[e][1] for c in counts), confidence
        )
        for e in EVENTS
    }
    return CanaryLog(
        client.model, set_fingerprint(canaries), digests, stable, limits, run_length
    )


def replay(
    client: LLMClient, canaries: Sequence[Canary], log: CanaryLog
) -> dict[str, Any]:
    """Send the set once, update the evidence and append the result to the log."""
    if set_fingerprint(canaries) != log.fingerprint:
        raise ValueError("the canary set differs from that of the reference")
    if client.model != log.model:
        raise ValueError(f"the reference was recorded for model '{log.model}'")
    replies = {c.id: ask(client, c) for c in canaries}
    row: dict[str, Any] = {"replay": len(log.replays) + 1}
    for event, (x, n) in _count(replies, log.digests, log.stable).items():
        detector = ChangeDetector(log.limits[event], log.statistics.get(event, 0.0))
        log.statistics[event] = detector.update(x, n)
        row[event] = x
        row[f"{event}_evidence"] = log.statistics[event]
    log.replays.append(row)
    return row


@dataclass(frozen=True)
class Behaviour:
    """Event rates of a simulated provider.

    ``reworded`` is the probability that a reply has another text with the
    same answer. Wrong and invalid replies have another text as well.
    """

    reworded: float = 0.05
    invalid: float = 0.002
    wrong: float = 0.005


CHANGES: dict[str, Behaviour] = {
    "no change": Behaviour(),
    "new wording, same answers": Behaviour(reworded=0.6),
    "3 points more wrong answers": Behaviour(wrong=0.035),
    "10 points more wrong answers": Behaviour(wrong=0.105),
    "5 points more invalid replies": Behaviour(invalid=0.052),
    "new wording, 3 points more wrong": Behaviour(reworded=0.6, wrong=0.035),
}


def _draw(
    rng: np.random.Generator, behaviour: Behaviour, replays: int, n: int
) -> np.ndarray:
    """Counts of changed, invalid and wrong replies by replay."""
    shape = (replays, n)
    invalid = rng.uniform(size=shape) < behaviour.invalid
    wrong = invalid | (rng.uniform(size=shape) < behaviour.wrong)
    changed = wrong | (rng.uniform(size=shape) < behaviour.reworded)
    return np.stack([changed.sum(1), invalid.sum(1), wrong.sum(1)], axis=1)


def _first(hit: ArrayLike) -> float:
    """Position of the first true entry, infinite if there is none."""
    flags = np.asarray(hit, dtype=bool)
    return float(np.argmax(flags) + 1) if flags.any() else np.inf


def detection_study(
    n: int = 80,
    reference_runs: int = 10,
    before: int = 365,
    after: int = 60,
    run_length: int = 365,
    repeats: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Delay of the alarms after a change, against a daily test.

    Every repeat simulates its own reference runs, ``before`` replays of the
    unchanged provider and ``after`` replays of the changed one. The daily
    test compares each replay alone with the same limits by an exact binomial
    test at 5%, split over the three event types.

    Returns
    -------
    DataFrame
        By change: share of repeats with a false alarm before the change, and
        for the others the share with an alarm after it and its median delay
        in replays, for any event and for wrong answers alone.
    """
    rng = np.random.default_rng([seed, 364])
    threshold = run_length * len(EVENTS)
    half = reference_runs - reference_runs // 2
    rows = []
    for name, behaviour in CHANGES.items():
        results = []
        for _ in range(repeats):
            events = _draw(rng, CHANGES["no change"], half, n).sum(axis=0)
            limits = [rate_limit(int(x), half * n) for x in events]
            counts = np.concatenate(
                [
                    _draw(rng, CHANGES["no change"], before, n),
                    _draw(rng, behaviour, after, n),
                ]
            )
            detectors = [ChangeDetector(p0) for p0 in limits]
            values = np.array(
                [[d.update(int(x), n) for d, x in zip(detectors, c)] for c in counts]
            )
            p_value = binom.sf(counts - 1, n, np.array(limits))
            alarm, daily = values >= threshold, p_value <= 0.05 / len(EVENTS)
            # A restart after a false alarm is not simulated, so delays are
            # reported for the other repeats only.
            results.append(
                {
                    "false_alarm": alarm[:before].any(),
                    "delay": _first(alarm[before:].any(axis=1)),
                    "delay_wrong": _first(alarm[before:, 2]),
                    "daily_false_alarm": daily[:before].any(),
                    "daily_delay": _first(daily[before:].any(axis=1)),
                }
            )
        table = pd.DataFrame(results)
        clean = table[~table["false_alarm"]]
        rows.append(
            {
                "change": name,
                "false_alarm": table["false_alarm"].mean(),
                "detected": np.isfinite(clean["delay"]).mean(),
                "median_delay": clean["delay"].median(),
                "detected_wrong": np.isfinite(clean["delay_wrong"]).mean(),
                "median_delay_wrong": clean["delay_wrong"].median(),
                "daily_false_alarm": table["daily_false_alarm"].mean(),
                "daily_median_delay": table["daily_delay"].median(),
            }
        )
    return pd.DataFrame(rows)


def offline_client() -> LLMClient:
    return MockLLM(offline_responder, model="offline-rules")
