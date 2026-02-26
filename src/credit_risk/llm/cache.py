"""Response cache and per-task cost and latency budgets for LLM calls.

The cache key is a SHA-256 fingerprint of the model name, the rendered system
and user prompts and the generation parameters. Any change to a prompt
template, its inputs or the model therefore misses the cache, so an old answer
can never be served for a new prompt version. Only calls at temperature zero
are cached, since a sampled reply is not meant to be reused.

A budget caps the billed cost and the number of billed calls of one task, for
example the notices of one batch, and sets a latency target per call. When the
next call would exceed the cost or call cap the client raises
:class:`BudgetExceeded`, and the caller falls back to its non-LLM path.
Latency is not enforced by cancelling calls; breaches are counted and
reported.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from credit_risk.llm.client import BudgetExceeded, LLMClient, LLMResponse, UsageLog

__all__ = [
    "Budget",
    "BudgetExceeded",
    "BudgetedClient",
    "CachingClient",
    "ResponseCache",
    "cache_key",
    "load_budgets",
]

BUDGET_FILE = Path(__file__).resolve().parents[3] / "configs" / "llm_budgets.yaml"


def cache_key(model: str, system: str, user: str, **params: object) -> str:
    payload = json.dumps(
        {"model": model, "system": system, "user": user, "params": params},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class ResponseCache:
    """Key-value store of responses, in memory or in a SQLite file.

    ``ttl_s`` expires entries after a fixed age; ``None`` keeps them until
    cleared. ``clock`` is injectable for tests.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        ttl_s: float | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.ttl_s = ttl_s
        self._clock = clock
        self._db = sqlite3.connect(str(path) if path else ":memory:")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses "
            "(key TEXT PRIMARY KEY, created REAL, payload TEXT)"
        )
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> LLMResponse | None:
        row = self._db.execute(
            "SELECT created, payload FROM responses WHERE key = ?", (key,)
        ).fetchone()
        if row is None or (
            self.ttl_s is not None and self._clock() - row[0] > self.ttl_s
        ):
            self.misses += 1
            return None
        self.hits += 1
        data = json.loads(row[1])
        return LLMResponse(**{**data, "latency_s": 0.0, "cached": True})

    def put(self, key: str, response: LLMResponse) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)",
            (key, self._clock(), json.dumps(asdict(response))),
        )
        self._db.commit()

    def clear(self) -> None:
        self._db.execute("DELETE FROM responses")
        self._db.commit()

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class CachingClient:
    """Serve repeated deterministic calls from a :class:`ResponseCache`."""

    def __init__(self, client: LLMClient, cache: ResponseCache | None = None) -> None:
        self.client = client
        self.model = client.model
        self.cache = cache or ResponseCache()

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> LLMResponse:
        params: dict[str, Any] = dict(
            temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
        )
        if temperature != 0.0:
            return self.client.complete(system, user, **params)
        key = cache_key(self.model, system, user, **params)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        response = self.client.complete(system, user, **params)
        self.cache.put(key, response)
        return response


@dataclass(frozen=True)
class Budget:
    """Limits for one task. ``None`` means no limit."""

    max_cost: float | None = None
    max_calls: int | None = None
    max_latency_s: float | None = None

    def __post_init__(self) -> None:
        for name in ("max_cost", "max_calls", "max_latency_s"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass
class BudgetedClient:
    """Enforce a task budget around a client, with an optional cache.

    A cache hit is returned before the budget is checked, so it is free and
    does not count as a billed call. The cost check uses the largest billed
    call so far as an estimate of the next one, so the cap is not overrun by
    more than the spread of call costs.
    """

    client: LLMClient
    task: str
    budget: Budget
    usage: UsageLog = field(default_factory=UsageLog)
    cache: ResponseCache | None = None
    latency_breaches: int = 0

    def __post_init__(self) -> None:
        self.model = self.client.model

    @property
    def billed_calls(self) -> int:
        return sum(not r.cached for r in self.usage.records)

    def _check(self) -> None:
        b = self.budget
        if b.max_calls is not None and self.billed_calls >= b.max_calls:
            raise BudgetExceeded(f"{self.task}: call budget of {b.max_calls} used")
        if b.max_cost is not None:
            costs = [self.usage.call_cost(r) for r in self.usage.records]
            if self.usage.cost + max(costs, default=0.0) > b.max_cost:
                raise BudgetExceeded(f"{self.task}: cost budget of {b.max_cost} used")

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> LLMResponse:
        params: dict[str, Any] = dict(
            temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
        )
        key = None
        if self.cache is not None and temperature == 0.0:
            key = cache_key(self.model, system, user, **params)
            hit = self.cache.get(key)
            if hit is not None:
                self.usage.add(hit)
                return hit
        self._check()
        response = self.client.complete(system, user, **params)
        self.usage.add(response)
        if key is not None and self.cache is not None:
            self.cache.put(key, response)
        limit = self.budget.max_latency_s
        if limit is not None and not response.cached and response.latency_s > limit:
            self.latency_breaches += 1
        return response

    def report(self) -> dict[str, float | int | str | bool]:
        billed = [r.latency_s for r in self.usage.records if not r.cached]
        n = len(self.usage.records)
        b = self.budget
        return {
            "task": self.task,
            "calls": n,
            "billed_calls": len(billed),
            "cache_hit_rate": round((n - len(billed)) / n, 4) if n else 0.0,
            "cost": round(self.usage.cost, 6),
            "p50_latency_s": round(float(np.percentile(billed, 50)), 4)
            if billed
            else 0.0,
            "p95_latency_s": round(float(np.percentile(billed, 95)), 4)
            if billed
            else 0.0,
            "latency_breaches": self.latency_breaches,
            "within_budget": (b.max_cost is None or self.usage.cost <= b.max_cost)
            and (b.max_calls is None or len(billed) <= b.max_calls)
            and self.latency_breaches == 0,
        }


def load_budgets(path: str | Path = BUDGET_FILE) -> dict[str, Budget]:
    """Budgets per task from YAML, for example ``adverse_action: {max_cost: 0.5}``."""
    from credit_risk.validation.config_schema import load_yaml

    raw = load_yaml(path, "llm_budgets")
    return {task: Budget(**(limits or {})) for task, limits in raw.items()}
