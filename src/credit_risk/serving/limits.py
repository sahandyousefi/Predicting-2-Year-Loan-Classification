"""Request size and rate limits for the scoring service.

Two ASGI middlewares protect the service before any validation or scoring
runs:

* :class:`BodySizeLimit` answers 413 when the body is larger than
  ``max_bytes``. A declared ``Content-Length`` above the limit is rejected
  without reading the body; a body without one is read up to the limit and
  rejected as soon as it exceeds it, so a client cannot bypass the check by
  streaming.
* :class:`RateLimit` keeps a token bucket per client. A bucket holds at most
  ``burst`` tokens and refills at ``rate`` tokens per second; a request takes
  one token, and a request that finds the bucket empty gets 429 with a
  ``Retry-After`` header giving the whole seconds until a token is available.
  ``/health`` is exempt so that probes are never throttled.

The batch size is limited separately by the request schema (at most 1,000
applicants), which answers 422.

Buckets live in the process. With several workers each enforces its own
limit, so the effective limit is the per-worker limit times the number of
workers; a shared limit needs a shared store or a gateway in front of the
service. Clients are keyed by the connection's address, since forwarded
headers can be set by the client unless a trusted proxy rewrites them.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass
from typing import Any

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

EXEMPT_PATHS = frozenset({"/health"})


@dataclass(frozen=True)
class LimitConfig:
    """Limits of the service; a rate of zero disables rate limiting."""

    max_body_bytes: int = 1_048_576
    rate_per_second: float = 50.0
    burst: int = 100
    max_clients: int = 10_000

    @classmethod
    def from_environment(cls) -> LimitConfig:
        """Read ``CREDIT_RISK_MAX_BODY_BYTES``, ``CREDIT_RISK_RATE_LIMIT`` and
        ``CREDIT_RISK_RATE_BURST``; unset variables keep the defaults."""
        env = os.environ
        default = cls()
        return cls(
            max_body_bytes=int(
                env.get("CREDIT_RISK_MAX_BODY_BYTES", default.max_body_bytes)
            ),
            rate_per_second=float(
                env.get("CREDIT_RISK_RATE_LIMIT", default.rate_per_second)
            ),
            burst=int(env.get("CREDIT_RISK_RATE_BURST", default.burst)),
        )


async def _reject(
    send: Send, status: int, detail: str, headers: dict[str, str] | None = None
) -> None:
    body = json.dumps({"detail": detail}).encode()
    raw = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
    ] + [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    await send({"type": "http.response.start", "status": status, "headers": raw})
    await send({"type": "http.response.body", "body": body})


class BodySizeLimit:
    """Rejects requests whose body exceeds ``max_bytes`` with 413."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        detail = f"request body larger than {self.max_bytes} bytes"
        headers = dict(scope.get("headers", []))
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                too_large = int(declared) > self.max_bytes
            except ValueError:
                await _reject(send, 400, "invalid Content-Length")
                return
            if too_large:
                await _reject(send, 413, detail)
                return
        messages: list[Message] = []
        size = 0
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] != "http.request":
                break
            size += len(message.get("body", b""))
            if size > self.max_bytes:
                await _reject(send, 413, detail)
                return
            if not message.get("more_body", False):
                break

        async def replay() -> Message:
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)


class TokenBuckets:
    """Token buckets per key, with the least recently seen keys evicted."""

    def __init__(
        self,
        rate: float,
        burst: int,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.rate = rate
        self.burst = burst
        self.max_keys = max_keys
        self.clock = clock
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def take(self, key: str) -> float:
        """Take a token for ``key``; returns 0 or the seconds to wait."""
        now = self.clock()
        tokens, last = self._buckets.pop(key, (float(self.burst), now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        wait = 0.0
        if tokens >= 1:
            tokens -= 1
        else:
            wait = (1 - tokens) / self.rate
        self._buckets[key] = (tokens, now)
        while len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
        return wait


class RateLimit:
    """Rejects requests beyond each client's token bucket with 429."""

    def __init__(self, app: ASGIApp, buckets: TokenBuckets) -> None:
        self.app = app
        self.buckets = buckets

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or self.buckets.rate <= 0
            or scope.get("path") in EXEMPT_PATHS
        ):
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        key = client[0] if client else "unknown"
        wait = self.buckets.take(key)
        if wait > 0:
            retry = str(max(1, math.ceil(wait)))
            await _reject(send, 429, "rate limit exceeded", {"Retry-After": retry})
            return
        await self.app(scope, receive, send)
