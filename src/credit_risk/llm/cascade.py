"""Cascade from a small to a large provider with a confidence gate.

Every application is first extracted by the small provider. A gate score
:math:`g \\in [0, 1]` is computed from that run, and the application is sent
to the large provider when :math:`g < \\tau`; the large result then replaces
the small one. Two gates are available:

* ``verbal``: the lowest confidence the small run states over its accepted
  fields (prompt ``application_extraction`` v3), set to zero when any field
  fails validation;
* ``agreement``: the small provider is run with several prompt versions and
  the gate is the lowest agreement share over the fields any run answered.

For a threshold :math:`\\tau` the cascade has escalation rate
:math:`e(\\tau)`, cost per application
:math:`c(\\tau) = c_S + e(\\tau)\\,c_L` and field accuracy :math:`a(\\tau)`.
Both runs are recorded once per application, so the whole curve over
:math:`\\tau` is computed without further calls. A threshold is on the
frontier when no other threshold is at most as costly and at least as
accurate with one inequality strict. The threshold is chosen on a
calibration split as the cheapest one inside the task budget whose accuracy
is within a tolerance of the large provider alone, and its accuracy gap to
the large provider is reported on held-out applications with a paired
bootstrap interval.

Correctness follows :mod:`credit_risk.llm.selective`: a stated field is
correct when the returned value matches it, and an unstated field that
receives a value counts as a hallucination.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.llm.cache import Budget
from credit_risk.llm.client import LLMClient, LLMResponse, MockLLM, UsageLog
from credit_risk.llm.confidence import VERBAL_VERSION, verbalizing_responder
from credit_risk.llm.extraction import FIELDS, FieldSpec, extract_fields
from credit_risk.llm.selective import (
    _matches,
    extract_with_agreement,
    noisy_rule_responder,
)

GATES = ("verbal", "agreement")


@dataclass
class MeteredClient:
    """Client wrapper that bills every call at the prices of its provider."""

    client: LLMClient
    usage: UsageLog = field(default_factory=UsageLog)

    def __post_init__(self) -> None:
        self.model = self.client.model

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
        self.usage.add(response)
        return response


def _score(
    values: dict[str, Any],
    truth: dict[str, Any],
    fields: tuple[FieldSpec, ...],
) -> dict[str, int]:
    stated = correct = unstated = halluc = 0
    for spec in fields:
        v, t = values.get(spec.name), truth.get(spec.name)
        if t is None:
            unstated += 1
            halluc += v is not None
        else:
            stated += 1
            correct += v is not None and _matches(spec, v, t)
    return {
        "stated": stated,
        "correct": correct,
        "unstated": unstated,
        "hallucinated": halluc,
    }


def _billed(meter: MeteredClient, start: tuple[int, float]) -> tuple[int, float]:
    calls, cost = start
    return len(meter.usage.records) - calls, meter.usage.cost - cost


def _mark(meter: MeteredClient) -> tuple[int, float]:
    return len(meter.usage.records), meter.usage.cost


def _small_run(
    text: str,
    gate: str,
    meter: MeteredClient,
    versions: Sequence[int],
    fields: tuple[FieldSpec, ...],
) -> tuple[dict[str, Any], float]:
    if gate == "verbal":
        result = extract_fields(text, meter, fields, version=versions[0])
        if result.needs_review:
            return result.values, 0.0
        stated = [c for c in result.confidence.values() if c is not None]
        return result.values, min(stated, default=1.0)
    votes = extract_with_agreement(text, [(meter, v) for v in versions], fields)
    answered = [v.confidence for v in votes.values() if v.value is not None]
    return {k: v.value for k, v in votes.items()}, min(answered, default=1.0)


def cascade_records(
    texts: Sequence[str],
    gold: Sequence[dict[str, Any]],
    small: MeteredClient,
    large: MeteredClient,
    gate: str = "verbal",
    small_versions: Sequence[int] = (VERBAL_VERSION,),
    large_version: int | None = None,
    fields: tuple[FieldSpec, ...] = FIELDS,
) -> pd.DataFrame:
    """Run both providers on every application and record gate, score, cost.

    Columns prefixed ``s_`` describe the small run and ``l_`` the large run.
    """
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}")
    if gate == "agreement" and len(small_versions) < 2:
        raise ValueError("the agreement gate needs at least two prompt versions")
    rows = []
    for i, (text, truth) in enumerate(zip(texts, gold)):
        mark = _mark(small)
        values, score = _small_run(text, gate, small, small_versions, fields)
        s_calls, s_cost = _billed(small, mark)
        mark = _mark(large)
        big = extract_fields(text, large, fields, version=large_version)
        l_calls, l_cost = _billed(large, mark)
        s, g = _score(values, truth, fields), _score(big.values, truth, fields)
        rows.append(
            {
                "application": i,
                "gate": float(score),
                **{f"s_{k}": v for k, v in s.items()},
                "s_calls": s_calls,
                "s_cost": s_cost,
                **{f"l_{k}": v for k, v in g.items()},
                "l_calls": l_calls,
                "l_cost": l_cost,
            }
        )
    return pd.DataFrame(rows)


def _outcome(
    records: pd.DataFrame, escalate: np.ndarray, small_used: bool = True
) -> dict[str, float]:
    def pick(name: str) -> np.ndarray:
        return np.where(escalate, records[f"l_{name}"], records[f"s_{name}"])

    stated, unstated = records["s_stated"].sum(), records["s_unstated"].sum()
    s_used = 1.0 if small_used else 0.0
    cost = s_used * records["s_cost"] + escalate * records["l_cost"]
    calls = s_used * records["s_calls"] + escalate * records["l_calls"]
    n = len(records)
    return {
        "escalation": float(escalate.mean()) if n else 0.0,
        "accuracy": float(pick("correct").sum() / stated) if stated else np.nan,
        "hallucination": (
            float(pick("hallucinated").sum() / unstated) if unstated else np.nan
        ),
        "calls": int(calls.sum()),
        "cost": float(cost.sum()),
        "cost_per_1000": float(1000 * cost.sum() / n) if n else 0.0,
    }


def _within(row: dict[str, float], budget: Budget | None) -> bool:
    if budget is None:
        return True
    ok_cost = budget.max_cost is None or row["cost"] <= budget.max_cost
    return ok_cost and (budget.max_calls is None or row["calls"] <= budget.max_calls)


def cascade_curve(
    records: pd.DataFrame,
    budget: Budget | None = None,
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Accuracy, cost and calls at each threshold, with the two endpoints.

    The default thresholds are 0, every distinct gate value and a value
    above one; a threshold that escalates the same applications as a lower
    one is dropped, so each attainable escalation set appears once. The row
    ``large only`` sends every application to the large provider without a
    small call. ``frontier`` marks rows not dominated in cost and accuracy.
    """
    gates = records["gate"].to_numpy()
    if thresholds is None:
        thresholds = [0.0, *sorted(set(np.round(gates, 6)) - {0.0}), 1.01]
    rows, seen = [], set()
    for tau in thresholds:
        mask = gates < tau
        key = mask.tobytes()
        if key in seen:
            continue
        seen.add(key)
        label = "small only" if not mask.any() else f"tau={tau:g}"
        rows.append(
            {"policy": label, "threshold": float(tau), **_outcome(records, mask)}
        )
    out = _outcome(records, np.ones(len(records), dtype=bool), small_used=False)
    rows.append({"policy": "large only", "threshold": np.nan, **out})
    curve = pd.DataFrame(rows)
    curve["within_budget"] = [_within(r, budget) for r in curve.to_dict("records")]
    curve["frontier"] = pareto_front(curve["cost"], curve["accuracy"])
    return curve


def pareto_front(cost: Sequence[float], accuracy: Sequence[float]) -> np.ndarray:
    """Mask of points that no other point beats in cost and accuracy."""
    c, a = np.asarray(cost, dtype=float), np.asarray(accuracy, dtype=float)
    keep = np.ones(len(c), dtype=bool)
    for i in range(len(c)):
        better = (c <= c[i]) & (a >= a[i]) & ((c < c[i]) | (a > a[i]))
        keep[i] = not better.any()
    return keep


def choose_threshold(
    records: pd.DataFrame,
    tolerance: float = 0.01,
    budget: Budget | None = None,
) -> float:
    """Cheapest policy within budget whose accuracy is near the large one.

    Candidates are every cascade threshold and the large provider alone,
    returned as ``inf``.

    ``budget`` applies to ``records`` as given; scale it with
    :func:`scale_budget` first when it is defined for another batch size.
    When no threshold qualifies, the most accurate one inside the budget is
    returned, and 0 (small only) when none is inside it.
    """
    curve = cascade_curve(records, budget)
    curve["threshold"] = curve["threshold"].fillna(np.inf)
    target = curve.loc[curve["policy"] == "large only", "accuracy"].iloc[0]
    allowed = curve[curve["within_budget"]]
    if allowed.empty:
        return 0.0
    good = allowed[allowed["accuracy"] >= target - tolerance]
    if good.empty:
        return float(allowed.sort_values("accuracy").iloc[-1]["threshold"])
    return float(good.sort_values(["cost", "threshold"]).iloc[0]["threshold"])


def _apply(records: pd.DataFrame, tau: float) -> dict[str, float]:
    if np.isinf(tau):
        return _outcome(records, np.ones(len(records), dtype=bool), small_used=False)
    return _outcome(records, records["gate"].to_numpy() < tau)


def accuracy_gap_interval(
    records: pd.DataFrame,
    tau: float,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap of cascade accuracy minus large-only accuracy.

    Applications are resampled, so the dependence between the fields of one
    application is kept.
    """
    escalate = records["gate"].to_numpy() < tau
    if np.isinf(tau):
        escalate[:] = True
    cascade = np.where(escalate, records["l_correct"], records["s_correct"])
    large = records["l_correct"].to_numpy()
    stated = records["s_stated"].to_numpy()
    rng = np.random.default_rng(seed)
    n = len(records)
    idx = rng.integers(0, n, size=(n_boot, n))
    denom = stated[idx].sum(axis=1)
    gaps = (cascade[idx].sum(axis=1) - large[idx].sum(axis=1)) / denom
    lo, hi = np.quantile(gaps, [alpha / 2, 1 - alpha / 2])
    return {
        "gap": float((cascade.sum() - large.sum()) / stated.sum()),
        "lower": float(lo),
        "upper": float(hi),
    }


def scale_budget(budget: Budget, batch: int, n: int) -> Budget:
    """Budget for ``n`` applications from one defined for ``batch``."""
    factor = n / batch
    return Budget(
        max_cost=None if budget.max_cost is None else budget.max_cost * factor,
        max_calls=(
            None
            if budget.max_calls is None
            else max(1, int(np.floor(budget.max_calls * factor)))
        ),
        max_latency_s=budget.max_latency_s,
    )


def evaluate_cascade(
    records: pd.DataFrame,
    budget: Budget | None = None,
    batch: int | None = None,
    calibration_share: float = 0.5,
    tolerance: float = 0.01,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Choose the threshold on a calibration split and report on the rest.

    ``budget`` is defined for a batch of ``batch`` applications and is
    scaled to the size of each split.
    """
    n_cal = int(round(len(records) * calibration_share))
    cal, test = records.iloc[:n_cal], records.iloc[n_cal:]

    def scaled(part: pd.DataFrame) -> Budget | None:
        if budget is None or batch is None:
            return budget
        return scale_budget(budget, batch, len(part))

    tau = choose_threshold(cal, tolerance, scaled(cal))
    curve = cascade_curve(test, scaled(test))
    chosen = _apply(test, tau)
    summary: dict[str, Any] = {"threshold": tau, "applications": len(test)}
    summary.update({f"test {k}": v for k, v in chosen.items()})
    summary["test within budget"] = _within(chosen, scaled(test))
    large = curve.loc[curve["policy"] == "large only"].iloc[0]
    summary["large only accuracy"] = float(large["accuracy"])
    summary["large only cost"] = float(large["cost"])
    summary["cost saving"] = (
        1.0 - chosen["cost"] / large["cost"] if large["cost"] > 0 else np.nan
    )
    gap = accuracy_gap_interval(test, tau, seed=seed)
    summary.update({f"accuracy gap {k}": v for k, v in gap.items()})
    return curve, summary


@dataclass(frozen=True)
class Prices:
    """Price per 1,000 prompt and completion tokens of one provider."""

    prompt: float
    completion: float

    def usage(self) -> UsageLog:
        return UsageLog(self.prompt, self.completion)


# Illustrative list prices of a small and a large hosted model, per 1k tokens.
SMALL_PRICES = Prices(0.00015, 0.0006)
LARGE_PRICES = Prices(0.0025, 0.01)


def simulated_providers(
    small_error: float = 0.08,
    large_error: float = 0.02,
    gate: str = "verbal",
    small_prices: Prices = SMALL_PRICES,
    large_prices: Prices = LARGE_PRICES,
    seed: int = 0,
) -> tuple[MeteredClient, MeteredClient]:
    """Small and large simulated providers with independent errors.

    Both are built on the rule-based reader with the error process of
    :func:`noisy_rule_responder`, so the large provider differs only by a
    lower error rate. Phrasings the reader misses are missed by both, which
    bounds what escalation can recover. With the verbal gate the small
    provider states a confidence as in :func:`verbalizing_responder`.
    """
    responder = (
        verbalizing_responder(small_error, seed=seed)
        if gate == "verbal"
        else noisy_rule_responder(small_error, seed=seed)
    )
    small = MeteredClient(MockLLM(responder, model="small-sim"), small_prices.usage())
    large = MeteredClient(
        MockLLM(noisy_rule_responder(large_error, seed=seed + 1000), model="large-sim"),
        large_prices.usage(),
    )
    return small, large


def cascade_study(
    texts: Sequence[str],
    gold: Sequence[dict[str, Any]],
    gate: str = "verbal",
    small_error: float = 0.08,
    large_error: float = 0.02,
    budget: Budget | None = None,
    batch: int | None = None,
    tolerance: float = 0.01,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Offline cascade study with simulated providers."""
    small, large = simulated_providers(small_error, large_error, gate, seed=seed)
    versions: tuple[int, ...] = (VERBAL_VERSION,) if gate == "verbal" else (1, 2)
    records = cascade_records(texts, gold, small, large, gate, versions)
    return evaluate_cascade(records, budget, batch, tolerance=tolerance, seed=seed)


__all__ = [
    "GATES",
    "LARGE_PRICES",
    "MeteredClient",
    "Prices",
    "SMALL_PRICES",
    "accuracy_gap_interval",
    "cascade_curve",
    "cascade_records",
    "cascade_study",
    "choose_threshold",
    "evaluate_cascade",
    "pareto_front",
    "scale_budget",
    "simulated_providers",
]
