import asyncio
import json
import logging

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from credit_risk.serving.api import create_app  # noqa: E402
from credit_risk.serving.app_logic import demo_bundle  # noqa: E402
from credit_risk.serving.limits import (  # noqa: E402
    BodySizeLimit,
    LimitConfig,
    TokenBuckets,
)

APPLICANT = {
    "rev_util": 0.3,
    "age": 45,
    "late_30_59": 0,
    "debt_ratio": 0.3,
    "monthly_inc": 5000,
    "open_credit": 6,
    "late_90": 0,
    "real_estate": 1,
    "late_60_89": 0,
    "dependents": 1,
}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture(scope="module")
def bundle():
    return demo_bundle(n=1200, seed=0)


def _client(bundle, clock=None, **limits):
    config = LimitConfig(**{"rate_per_second": 0, **limits})
    return TestClient(create_app(bundle, "b", limits=config, clock=clock))


def test_declared_oversized_body_is_rejected(bundle):
    client = _client(bundle, max_body_bytes=2_000)
    batch = {"applicants": [APPLICANT] * 20}
    resp = client.post("/score/batch", json=batch)
    assert resp.status_code == 413
    assert "larger than 2000 bytes" in resp.json()["detail"]
    assert client.post("/score", json=APPLICANT).status_code == 200


def test_streamed_body_without_length_is_rejected(bundle):
    client = _client(bundle, max_body_bytes=500)
    chunks = [json.dumps(APPLICANT).encode()] * 3
    resp = client.post(
        "/score", content=iter(chunks), headers={"Content-Type": "application/json"}
    )
    assert resp.status_code == 413


def test_invalid_content_length_is_rejected():
    sent = []

    async def app(scope, receive, send):
        raise AssertionError("must not be called")

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "headers": [(b"content-length", b"abc")]}
    asyncio.run(BodySizeLimit(app, 100)(scope, receive, send))
    assert sent[0]["status"] == 400


def test_body_is_replayed_to_the_app():
    seen = []

    async def app(scope, receive, send):
        while True:
            message = await receive()
            seen.append(message.get("body", b""))
            if not message.get("more_body"):
                break

    parts = iter(
        [
            {"type": "http.request", "body": b"ab", "more_body": True},
            {"type": "http.request", "body": b"cd", "more_body": False},
        ]
    )

    async def receive():
        return next(parts)

    async def send(message):
        pass

    asyncio.run(BodySizeLimit(app, 10)({"type": "http", "headers": []}, receive, send))
    assert b"".join(seen) == b"abcd"


def test_batch_over_schema_limit_is_unprocessable(bundle):
    client = _client(bundle)
    resp = client.post("/score/batch", json={"applicants": [APPLICANT] * 1001})
    assert resp.status_code == 422


def test_rate_limit_rejects_after_burst_and_recovers(bundle):
    clock = Clock()
    client = _client(bundle, clock=clock, rate_per_second=2, burst=3)
    codes = [client.post("/score", json=APPLICANT).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    rejected = client.post("/score", json=APPLICANT)
    assert rejected.headers["Retry-After"] == "1"
    assert rejected.json() == {"detail": "rate limit exceeded"}
    clock.t += 0.5
    assert client.post("/score", json=APPLICANT).status_code == 200
    assert client.post("/score", json=APPLICANT).status_code == 429


def test_health_is_never_throttled(bundle):
    client = _client(bundle, clock=Clock(), rate_per_second=1, burst=1)
    assert all(client.get("/health").status_code == 200 for _ in range(10))


def test_rejections_are_logged(bundle, caplog, monkeypatch):
    client = _client(bundle, clock=Clock(), rate_per_second=1, burst=1)
    # The service logger does not propagate, and caplog listens on the root.
    monkeypatch.setattr(logging.getLogger("credit_risk.requests"), "propagate", True)
    client.post("/score", json=APPLICANT)
    with caplog.at_level("WARNING", logger="credit_risk.requests"):
        client.post("/score", json=APPLICANT)
    record = [r for r in caplog.records if r.levelname == "WARNING"][-1]
    assert record.fields["status"] == 429 and record.fields["route"] == "/score"


def test_token_bucket_arithmetic():
    clock = Clock()
    buckets = TokenBuckets(rate=4, burst=2, clock=clock)
    assert buckets.take("a") == 0 and buckets.take("a") == 0
    assert buckets.take("a") == pytest.approx(0.25)
    assert buckets.take("b") == 0
    clock.t = 10
    assert buckets.take("a") == 0


def test_least_recent_clients_are_evicted():
    buckets = TokenBuckets(rate=1, burst=1, max_keys=2, clock=Clock())
    for key in ("a", "b", "c"):
        buckets.take(key)
    assert list(buckets._buckets) == ["b", "c"]


def test_config_from_environment(monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_MAX_BODY_BYTES", "2048")
    monkeypatch.setenv("CREDIT_RISK_RATE_LIMIT", "0")
    config = LimitConfig.from_environment()
    assert config.max_body_bytes == 2048 and config.rate_per_second == 0
    assert config.burst == LimitConfig().burst
