from __future__ import annotations

import re
import uuid

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Response

from credit_risk import __version__
from credit_risk.explain.reason_codes import reason_codes
from credit_risk.explain.shap_explain import explain
from credit_risk.features.engineering import add_engineered_features
from credit_risk.models.bundle_registry import bundle_from_environment
from credit_risk.models.persistence import ModelBundle
from credit_risk.serving.contract import check_compatible, current_contract
from credit_risk.serving.schemas import (
    API_SCHEMA_VERSION,
    ATTRIBUTE_FIELDS,
    BatchRequest,
    BatchResponse,
    Reason,
    ScoreRequest,
    ScoreResponse,
)
from credit_risk.serving.shadow import ShadowScorer, shadow_from_environment

VERSION_HEADER = "X-Schema-Version"
REQUEST_ID_HEADER = "X-Request-ID"
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _request_id(given: str | None, response: Response) -> str:
    # A client id is kept only if it is short and safe to write to logs.
    rid = given if given and _REQUEST_ID.match(given) else uuid.uuid4().hex
    response.headers[REQUEST_ID_HEADER] = rid
    return rid


def _negotiate(requested: str | None, response: Response) -> None:
    # A request without the header is read as the current version.
    if requested is not None:
        try:
            check_compatible(requested)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
    response.headers[VERSION_HEADER] = API_SCHEMA_VERSION


def _raw(applicants: list[ScoreRequest]) -> pd.DataFrame:
    rows = [a.model_dump(include=set(ATTRIBUTE_FIELDS)) for a in applicants]
    return pd.DataFrame(rows, columns=list(ATTRIBUTE_FIELDS)).astype(float)


def _score(
    bundle: ModelBundle, raw: pd.DataFrame, applicants: list[ScoreRequest]
) -> list[ScoreResponse]:
    X = add_engineered_features(raw)[bundle.features]
    pd_hat = bundle.model.predict_proba(X)[:, 1]
    all_reasons = reason_codes(explain(bundle.model, X, bundle.background))
    results = []
    for applicant, p, reasons in zip(applicants, pd_hat, all_reasons):
        decision = "approve" if p < bundle.threshold else "decline"
        results.append(
            ScoreResponse(
                pd=round(float(p), 6),
                decision=decision,
                threshold=round(bundle.threshold, 6),
                reasons=[Reason(**r.to_dict()) for r in reasons]
                if decision == "decline"
                else [],
                application_id=applicant.application_id,
            )
        )
    return results


def create_app(
    bundle: ModelBundle | None = None,
    bundle_id: str | None = None,
    shadow: ShadowScorer | None = None,
) -> FastAPI:
    """Build the scoring service.

    Without a bundle, the production bundle of the registry in
    ``CREDIT_RISK_REGISTRY`` is served, or, if that is not set, the file in
    ``CREDIT_RISK_MODEL`` (default ``artifacts/model.joblib``), and a
    challenger configured by :func:`shadow_from_environment` is scored in
    shadow. With ``shadow``, that challenger is scored after each response
    and logged; its results are never returned.
    """
    if bundle is None:
        bundle_id, bundle = bundle_from_environment()
        shadow = shadow or shadow_from_environment()
    app = FastAPI(title="Credit Risk Scoring", version=__version__)

    def _respond(
        applicants: list[ScoreRequest],
        request_ids: list[str],
        background: BackgroundTasks,
    ) -> list[ScoreResponse]:
        raw = _raw(applicants)
        results = _score(bundle, raw, applicants)
        if shadow is not None:
            background.add_task(
                shadow.record,
                request_ids,
                raw,
                [r.pd for r in results],
                [r.decision for r in results],
                bundle_id,
            )
        return results

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/version")
    def version() -> dict[str, object]:
        return {
            "bundle_id": bundle_id,
            "package_version": bundle.package_version,
            "threshold": bundle.threshold,
            "features": bundle.features,
            **bundle.metadata,
        }

    @app.get("/schema")
    def schema() -> dict[str, object]:
        return current_contract()

    @app.post("/score", response_model=ScoreResponse)
    def score(
        applicant: ScoreRequest,
        response: Response,
        background: BackgroundTasks,
        x_schema_version: str | None = Header(default=None),
        x_request_id: str | None = Header(default=None),
    ) -> ScoreResponse:
        _negotiate(x_schema_version, response)
        rid = _request_id(x_request_id, response)
        return _respond([applicant], [rid], background)[0]

    @app.post("/score/batch", response_model=BatchResponse)
    def score_batch(
        request: BatchRequest,
        response: Response,
        background: BackgroundTasks,
        x_schema_version: str | None = Header(default=None),
        x_request_id: str | None = Header(default=None),
    ) -> BatchResponse:
        _negotiate(x_schema_version, response)
        rid = _request_id(x_request_id, response)
        ids = [f"{rid}-{i}" for i in range(len(request.applicants))]
        return BatchResponse(results=_respond(request.applicants, ids, background))

    return app
