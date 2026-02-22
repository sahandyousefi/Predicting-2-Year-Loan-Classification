import copy
import json

import pytest

pytest.importorskip("pydantic")

from credit_risk.serving.contract import (  # noqa: E402
    breaking_changes,
    check_compatible,
    current_contract,
    example_payloads,
    load_contract,
    parse_version,
    stored_versions,
)
from credit_risk.serving.schemas import API_SCHEMA_VERSION  # noqa: E402

CURRENT_MAJOR = parse_version(API_SCHEMA_VERSION)[0]


def _same_major(version: str) -> bool:
    return parse_version(version)[0] == CURRENT_MAJOR


def test_current_version_is_stored():
    assert API_SCHEMA_VERSION in stored_versions()


def test_stored_current_contract_matches_code():
    # A schema change without a version bump fails here.
    stored = load_contract(API_SCHEMA_VERSION)
    assert stored == json.loads(json.dumps(current_contract()))


@pytest.mark.parametrize("version", [v for v in stored_versions() if _same_major(v)])
def test_older_contracts_are_compatible(version):
    assert breaking_changes(load_contract(version), current_contract()) == []


@pytest.mark.parametrize("version", stored_versions())
def test_every_version_has_examples(version):
    endpoints = {endpoint for endpoint, _ in example_payloads(version)}
    assert endpoints <= {"score", "batch"}
    assert "score" in endpoints


def test_parse_version_rejects_malformed():
    with pytest.raises(ValueError):
        parse_version("1")
    with pytest.raises(ValueError):
        parse_version("v1.0")


def test_check_compatible():
    major, minor = parse_version(API_SCHEMA_VERSION)
    check_compatible(f"{major}.0")
    with pytest.raises(ValueError, match="newer"):
        check_compatible(f"{major}.{minor + 1}")
    with pytest.raises(ValueError, match="not supported"):
        check_compatible(f"{major + 1}.0")


@pytest.fixture
def contract():
    return copy.deepcopy(current_contract())


def test_detects_removed_request_property(contract):
    new = copy.deepcopy(contract)
    del new["request"]["score"]["properties"]["dependents"]
    new["request"]["score"]["required"].remove("dependents")
    issues = breaking_changes(contract, new)
    assert any("dependents: property removed" in i for i in issues)


def test_detects_new_required_property(contract):
    new = copy.deepcopy(contract)
    new["request"]["score"]["required"].append("application_id")
    issues = breaking_changes(contract, new)
    assert any("application_id: became required" in i for i in issues)


def test_detects_tightened_bound(contract):
    new = copy.deepcopy(contract)
    new["request"]["score"]["properties"]["age"]["minimum"] = 21
    issues = breaking_changes(contract, new)
    assert issues == ["request.score.age: minimum tightened to 21"]


def test_detects_narrowed_type(contract):
    new = copy.deepcopy(contract)
    new["request"]["score"]["properties"]["rev_util"]["type"] = "integer"
    issues = breaking_changes(contract, new)
    assert any("rev_util: no longer accepts type number" in i for i in issues)


def test_widening_integer_to_number_is_compatible(contract):
    new = copy.deepcopy(contract)
    new["request"]["score"]["properties"]["late_90"]["type"] = "number"
    assert breaking_changes(contract, new) == []


def test_detects_change_inside_batch_items(contract):
    new = copy.deepcopy(contract)
    defs = new["request"]["batch"]["$defs"]
    (name,) = [k for k in defs if "dependents" in defs[k].get("properties", {})]
    defs[name]["properties"]["dependents"]["maximum"] = 10
    issues = breaking_changes(contract, new)
    assert issues == ["request.batch.applicants[].dependents: maximum tightened to 10"]


def test_detects_removed_response_property(contract):
    new = copy.deepcopy(contract)
    del new["response"]["score"]["properties"]["threshold"]
    new["response"]["score"]["required"].remove("threshold")
    issues = breaking_changes(contract, new)
    assert issues == ["response.score.threshold: property removed"]


def test_detects_optional_response_property(contract):
    new = copy.deepcopy(contract)
    new["response"]["score"]["required"].remove("pd")
    issues = breaking_changes(contract, new)
    assert issues == ["response.score.pd: no longer guaranteed"]


def test_optional_request_property_is_compatible(contract):
    new = copy.deepcopy(contract)
    new["request"]["score"]["properties"]["channel"] = {"type": "string"}
    assert breaking_changes(contract, new) == []


# Replay of stored payloads against the service.

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from credit_risk.features.engineering import FEATURE_COLUMNS, build_xy  # noqa: E402
from credit_risk.models.persistence import ModelBundle  # noqa: E402
from credit_risk.models.train import build_pipeline  # noqa: E402


@pytest.fixture(scope="module")
def client(credit_df):
    from credit_risk.serving.api import create_app

    X, y = build_xy(credit_df)
    bundle = ModelBundle(
        model=build_pipeline().fit(X, y),
        features=list(FEATURE_COLUMNS),
        threshold=0.5,
        background=X.sample(200, random_state=0),
    )
    return TestClient(create_app(bundle))


def _required(schema, node):
    if "$ref" in node:
        node = schema["$defs"][node["$ref"].rsplit("/", 1)[-1]]
    return node.get("required", []), node


def _assert_conforms(body, schema, node=None):
    required, node = _required(schema, node or schema)
    for name in required:
        assert name in body, name
        prop = node["properties"][name]
        if prop.get("type") == "array" and "$ref" in prop.get("items", {}):
            for item in body[name]:
                _assert_conforms(item, schema, prop["items"])


CASES = [
    (version, endpoint, payload)
    for version in stored_versions()
    if _same_major(version)
    for endpoint, payload in example_payloads(version)
]


@pytest.mark.parametrize(
    "version,endpoint,payload",
    CASES,
    ids=[f"v{v}-{e}-{i}" for i, (v, e, _) in enumerate(CASES)],
)
def test_stored_payloads_still_score(client, version, endpoint, payload):
    url = "/score" if endpoint == "score" else "/score/batch"
    response = client.post(url, json=payload, headers={"X-Schema-Version": version})
    assert response.status_code == 200, response.text
    assert response.headers["X-Schema-Version"] == API_SCHEMA_VERSION
    promised = load_contract(version)["response"][endpoint]
    _assert_conforms(response.json(), promised)


def test_application_id_is_echoed(client):
    (payload,) = [p for e, p in example_payloads(API_SCHEMA_VERSION) if e == "score"][
        :1
    ]
    body = client.post("/score", json=payload).json()
    assert body["application_id"] == payload["application_id"]
    assert body["schema_version"] == API_SCHEMA_VERSION


def test_unsupported_major_version_rejected(client):
    _, payload = next(iter(example_payloads(API_SCHEMA_VERSION)))
    response = client.post(
        "/score/batch" if "applicants" in payload else "/score",
        json=payload,
        headers={"X-Schema-Version": f"{CURRENT_MAJOR + 1}.0"},
    )
    assert response.status_code == 400


def test_schema_endpoint(client):
    body = client.get("/schema").json()
    assert body["version"] == API_SCHEMA_VERSION
    assert set(body["request"]) == {"score", "batch"}


def test_cli_api_contract(capsys):
    from credit_risk.cli import main

    assert main(["api-contract"]) == 0
    out = capsys.readouterr().out
    assert f"v{API_SCHEMA_VERSION}: matches" in out
