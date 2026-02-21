"""Structured JSON request logs for the scoring service.

Every HTTP request produces one JSON line with a fixed set of fields: the
request id, method, route, status, latency, schema version, the number of
applicants scored, the number of declines, the bundle id and, for a failure,
the exception type. Request and response bodies, headers other than the
request id, query strings and exception messages are never logged, because
any of them can carry an applicant's attributes or identifiers.

Two controls enforce this. Records are built from an allowlist,
:data:`LOG_FIELDS`, and the formatter drops any other key, so a field added
by mistake does not reach the log. The tests send requests with personal data
in every free-text position and check each log line with the detectors of
:mod:`credit_risk.llm.pii` and against the submitted values.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import IO, Any

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from credit_risk.llm.pii import detect

LOGGER_NAME = "credit_risk.requests"
REQUEST_ID_HEADER = "X-Request-ID"
LOG_FIELDS = (
    "timestamp",
    "level",
    "event",
    "request_id",
    "method",
    "route",
    "status",
    "latency_ms",
    "schema_version",
    "n_applicants",
    "n_declined",
    "bundle_id",
    "error_type",
)
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def request_id(given: str | None) -> str:
    """The client's id if it is short, log-safe and not personal data.

    An id made of safe characters can still be a social security or phone
    number, so it is also screened with the personal data detectors; any id
    that fails is replaced by a new one.
    """
    if given and _REQUEST_ID.match(given) and not detect(given):
        return given
    return uuid.uuid4().hex


class JsonFormatter(logging.Formatter):
    """One JSON object per record, restricted to :data:`LOG_FIELDS`."""

    def format(self, record: logging.LogRecord) -> str:
        fields: dict[str, Any] = getattr(record, "fields", {})
        out = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname.lower(),
            "event": record.getMessage(),
            **fields,
        }
        return json.dumps({k: out[k] for k in LOG_FIELDS if k in out}, sort_keys=False)


def request_logger(stream: IO[str] | None = None) -> logging.Logger:
    """The service's request logger, with a JSON handler on ``stream``.

    A handler is added only if the logger has none, so an application that
    configures logging itself keeps its own handlers.
    """
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler(stream or sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def _route(request: Request) -> str:
    # The route template, not the raw path, so ids in a path are not logged.
    route = request.scope.get("route")
    if route is not None:
        return route.path
    # Requests rejected before routing (size or rate limits) keep a known path.
    known = {getattr(r, "path", None) for r in request.app.routes}
    return request.url.path if request.url.path in known else "unmatched"


class RequestLogMiddleware(BaseHTTPMiddleware):
    """Assigns a request id and writes one log record per request.

    Endpoints may add counts to ``request.state.log_fields``; only keys in
    :data:`LOG_FIELDS` are kept by the formatter.
    """

    def __init__(self, app, logger: logging.Logger, bundle_id: str | None) -> None:
        super().__init__(app)
        self.logger = logger
        self.bundle_id = bundle_id

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        rid = request_id(request.headers.get(REQUEST_ID_HEADER))
        request.state.request_id = rid
        request.state.log_fields = {}
        start = time.perf_counter()
        fields: dict[str, Any] = {
            "request_id": rid,
            "method": request.method,
            "bundle_id": self.bundle_id,
        }
        try:
            response = await call_next(request)
        except Exception as exc:
            fields.update(
                route=_route(request),
                status=500,
                latency_ms=round((time.perf_counter() - start) * 1000, 3),
                error_type=type(exc).__name__,
            )
            self.logger.error("request", extra={"fields": fields})
            raise
        fields.update(
            route=_route(request),
            status=response.status_code,
            latency_ms=round((time.perf_counter() - start) * 1000, 3),
            schema_version=response.headers.get("X-Schema-Version"),
            **request.state.log_fields,
        )
        response.headers[REQUEST_ID_HEADER] = rid
        level = logging.WARNING if response.status_code >= 400 else logging.INFO
        self.logger.log(level, "request", extra={"fields": fields})
        return response
