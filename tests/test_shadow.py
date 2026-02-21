import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from credit_risk.cli import main  # noqa: E402
from credit_risk.models.persistence import ModelBundle, save_bundle  # noqa: E402
from credit_risk.serving.api import create_app  # noqa: E402
from credit_risk.serving.app_logic import demo_bundle  # noqa: E402
from credit_risk.serving.schemas import ATTRIBUTE_FIELDS  # noqa: E402
from credit_risk.serving.shadow import (  # noqa: E402
    SHADOW_FIELDS,
    ShadowScorer,
    disagreement_report,
    read_shadow_log,
    shadow_from_environment,
)

APPLICANT = {
    "rev_util": 0.6,
    "age": 41,
    "late_30_59": 1,
    "debt_ratio": 0.4,
    "monthly_inc": 4200,
    "open_credit": 7,
    "late_90": 0,
    "real_estate": 1,
    "late_60_89": 0,
    "dependents": 1,
}


@pytest.fixture(scope="module")
def champion():
    return demo_bundle(n=1200, seed=0)


@pytest.fixture(scope="module")
def challenger():
    return demo_bundle(n=1200, seed=1)


def _client(champion, shadow):
    return TestClient(create_app(champion, "champ", shadow=shadow))


def test_shadow_result_is_logged_and_not_returned(tmp_path, champion, challenger):
    log = tmp_path / "shadow.jsonl"
    client = _client(champion, ShadowScorer(challenger, log, "chall"))
    resp = client.post("/score", json=APPLICANT, headers={"X-Request-ID": "req-1"})
    body = resp.json()
    assert resp.headers["X-Request-ID"] == "req-1"
    assert set(body) == {
        "pd",
        "decision",
        "threshold",
        "reasons",
        "application_id",
        "schema_version",
    }
    (record,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert set(record) == set(SHADOW_FIELDS)
    assert record["request_id"] == "req-1"
    assert record["champion_pd"] == body["pd"]
    assert record["champion_decision"] == body["decision"]
    assert (record["champion_id"], record["challenger_id"]) == ("champ", "chall")
    assert record["error"] is None and 0 < record["challenger_pd"] < 1


def test_response_is_identical_with_and_without_shadow(tmp_path, champion, challenger):
    plain = _client(champion, None).post("/score", json=APPLICANT).json()
    shadow = ShadowScorer(challenger, tmp_path / "s.jsonl", "chall")
    shadowed = _client(champion, shadow).post("/score", json=APPLICANT).json()
    assert plain == shadowed


def test_log_holds_no_applicant_attributes(tmp_path, champion, challenger):
    log = tmp_path / "shadow.jsonl"
    client = _client(champion, ShadowScorer(challenger, log))
    client.post("/score", json={**APPLICANT, "application_id": "A-77"})
    text = log.read_text()
    assert not any(f'"{field}"' in text for field in ATTRIBUTE_FIELDS)
    assert "A-77" not in text and "4200" not in text


def test_batch_ids_are_derived_from_the_request_id(tmp_path, champion, challenger):
    log = tmp_path / "shadow.jsonl"
    client = _client(champion, ShadowScorer(challenger, log))
    resp = client.post("/score/batch", json={"applicants": [APPLICANT] * 3})
    rid = resp.headers["X-Request-ID"]
    assert list(read_shadow_log(log)["request_id"]) == [f"{rid}-{i}" for i in range(3)]


def test_unsafe_request_id_is_replaced(tmp_path, champion):
    resp = _client(champion, None).post(
        "/score", json=APPLICANT, headers={"X-Request-ID": "x\nforged log line"}
    )
    assert len(resp.headers["X-Request-ID"]) == 32


def test_challenger_failure_never_reaches_the_client(tmp_path, champion):
    broken = ModelBundle(
        model=champion.model,
        features=[*champion.features, "not_a_feature"],
        threshold=champion.threshold,
        background=champion.background,
    )
    log = tmp_path / "shadow.jsonl"
    resp = _client(champion, ShadowScorer(broken, log)).post("/score", json=APPLICANT)
    assert resp.status_code == 200
    record = read_shadow_log(log).iloc[0]
    assert "KeyError" in record["error"] and pd.isna(record["challenger_pd"])
    assert disagreement_report(read_shadow_log(log)) == {"n_requests": 1, "n_errors": 1}


def _log(champ_pd, chall_pd, threshold=0.5):
    champ_pd, chall_pd = np.asarray(champ_pd), np.asarray(chall_pd)
    return pd.DataFrame(
        {
            "request_id": [str(i) for i in range(len(champ_pd))],
            "champion_pd": champ_pd,
            "challenger_pd": chall_pd,
            "champion_decision": np.where(champ_pd < threshold, "approve", "decline"),
            "challenger_decision": np.where(chall_pd < threshold, "approve", "decline"),
            "error": None,
        }
    )


def test_report_on_identical_models():
    report = disagreement_report(_log([0.1, 0.3, 0.7, 0.9], [0.1, 0.3, 0.7, 0.9]))
    assert report["agreement"] == 1 and report["kappa"] == 1
    assert report["swap_in"] == report["swap_out"] == 0
    assert report["mean_abs_pd_difference"] == 0 and report["spearman_pd"] == 1


def test_report_swap_sets():
    report = disagreement_report(_log([0.1, 0.4, 0.6, 0.9], [0.2, 0.6, 0.4, 0.95]))
    assert report["swap_out"] == 1 and report["swap_in"] == 1
    assert report["agreement"] == 0.5
    assert report["champion_approval_rate"] == report["challenger_approval_rate"]


def test_shadow_from_environment(tmp_path, monkeypatch, challenger):
    assert shadow_from_environment() is None
    path = save_bundle(challenger, tmp_path / "challenger.joblib")
    monkeypatch.setenv("CREDIT_RISK_SHADOW_MODEL", str(path))
    monkeypatch.setenv("CREDIT_RISK_SHADOW_LOG", str(tmp_path / "log.jsonl"))
    scorer = shadow_from_environment()
    assert scorer.bundle_id == "challenger.joblib"
    assert scorer.log_path == tmp_path / "log.jsonl"


def test_cli_report(tmp_path, champion, challenger, capsys):
    log = tmp_path / "shadow.jsonl"
    client = _client(champion, ShadowScorer(challenger, log))
    applicants = [{**APPLICANT, "rev_util": u} for u in (0.1, 0.3, 0.5, 0.7, 0.9)]
    client.post("/score/batch", json={"applicants": applicants})
    assert main(["shadow-report", str(log)]) == 0
    out = capsys.readouterr().out
    assert "agreement" in out and "| n_requests | 5 |" in out
