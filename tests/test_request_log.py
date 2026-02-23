import io
import json
import logging

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from credit_risk.llm.pii import detect  # noqa: E402
from credit_risk.serving.api import create_app  # noqa: E402
from credit_risk.serving.app_logic import demo_bundle  # noqa: E402
from credit_risk.serving.request_log import (  # noqa: E402
    LOG_FIELDS,
    JsonFormatter,
    request_id,
)

APPLICANT = {
    "rev_util": 0.97,
    "age": 37,
    "late_30_59": 4,
    "debt_ratio": 0.83,
    "monthly_inc": 3171,
    "open_credit": 13,
    "late_90": 2,
    "real_estate": 0,
    "late_60_89": 1,
    "dependents": 3,
}
PII = [
    "maria.lopez@example.com",
    "123-45-6789",
    "(312) 555-0187",
    "4111 1111 1111 1111",
]


@pytest.fixture(scope="module")
def bundle():
    return demo_bundle(n=1200, seed=0)


@pytest.fixture
def logged(bundle):
    stream = io.StringIO()
    logger = logging.getLogger("credit_risk.requests.test")
    logger.handlers.clear()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    client = TestClient(create_app(bundle, "bundle-01", logger=logger))

    def lines():
        return [json.loads(line) for line in stream.getvalue().splitlines()]

    return client, lines, stream


def test_one_json_line_per_request(logged):
    client, lines, _ = logged
    client.get("/health")
    client.post("/score", json=APPLICANT, headers={"X-Request-ID": "abc-123"})
    health, score = lines()
    assert health["route"] == "/health" and health["status"] == 200
    assert score["request_id"] == "abc-123" and score["route"] == "/score"
    assert score["n_applicants"] == 1 and score["n_declined"] in (0, 1)
    assert score["bundle_id"] == "bundle-01" and score["schema_version"] == "1.1"
    assert score["latency_ms"] > 0 and score["level"] == "info"
    assert all(set(r) <= set(LOG_FIELDS) for r in lines())


def test_request_id_is_returned_and_matches_the_log(logged):
    client, lines, _ = logged
    resp = client.post("/score", json=APPLICANT)
    assert resp.headers["X-Request-ID"] == lines()[0]["request_id"]


def test_batch_counts(logged):
    client, lines, _ = logged
    client.post("/score/batch", json={"applicants": [APPLICANT] * 4})
    (record,) = lines()
    assert record["n_applicants"] == 4 and record["route"] == "/score/batch"


def test_rejected_requests_are_logged_as_warnings(logged):
    client, lines, _ = logged
    client.post("/score", json={**APPLICANT, "monthly_inc": -5})
    client.post("/score", json=APPLICANT, headers={"X-Schema-Version": "2.0"})
    invalid, version = lines()
    assert invalid["status"] == 422 and invalid["level"] == "warning"
    assert version["status"] == 400


def test_logs_hold_no_personal_data(logged):
    client, lines, stream = logged
    for i, value in enumerate(PII):
        client.post(
            "/score",
            json={**APPLICANT, "application_id": value[:64]},
            headers={"X-Request-ID": value},
        )
        client.post(f"/score?email={value}", json=APPLICANT)
        client.post("/score", json={**APPLICANT, "notes": value, "age": 17 + i})
    text = stream.getvalue()
    assert len(lines()) == 3 * len(PII)
    for line in text.splitlines():
        assert detect(line) == [], line
    for value in PII:
        assert value not in text
    # Timestamps, latencies and generated ids can contain the input digits by chance.
    generated = ("timestamp", "latency_ms", "request_id")
    for record in lines():
        assert len(record["request_id"]) == 32
        assert isinstance(record["latency_ms"], float)
        rest = json.dumps({k: v for k, v in record.items() if k not in generated})
        for value in ("3171", "0.97", "0.83"):
            assert value not in rest


def test_formatter_drops_fields_outside_the_allowlist():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "request", None, None)
    record.fields = {"request_id": "r1", "body": {"monthly_inc": 5000}}
    out = json.loads(JsonFormatter().format(record))
    assert out["request_id"] == "r1" and "body" not in out


@pytest.mark.parametrize(
    "given, kept",
    [
        ("req-1.a_B", True),
        ("x" * 64, True),
        ("x" * 65, False),
        ("a b", False),
        ("123-45-6789", False),
        ("312-555-0187", False),
    ],
)
def test_request_id_rules(given, kept):
    assert (request_id(given) == given) is kept
    assert len(request_id(None)) == 32


def test_unmatched_route_is_not_logged_by_path(logged):
    client, lines, _ = logged
    client.get("/applicants/123-45-6789")
    (record,) = lines()
    assert record["status"] == 404 and record["route"] == "unmatched"
