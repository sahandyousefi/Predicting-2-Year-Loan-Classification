from __future__ import annotations

import logging
import time
from collections.abc import Callable

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, Response

from credit_risk import __version__
from credit_risk.explain.reason_codes import reason_codes
from credit_risk.explain.shap_explain import explain
from credit_risk.features.engineering import add_engineered_features
from credit_risk.models.bundle_registry import bundle_from_environment
from credit_risk.models.persistence import ModelBundle
from credit_risk.serving.contract import check_compatible, current_contract
from credit_risk.serving.limits import (
    BodySizeLimit,
    LimitConfig,
    RateLimit,
    TokenBuckets,
)
from credit_risk.serving.request_log import RequestLogMiddleware, request_logger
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
    logger: logging.Logger | None = None,
    limits: LimitConfig | None = None,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    """Build the scoring service.

    Without a bundle, the production bundle of the registry in
    ``CREDIT_RISK_REGISTRY`` is served, or, if that is not set, the file in
    ``CREDIT_RISK_MODEL`` (default ``artifacts/model.joblib``), and a
    challenger configured by :func:`shadow_from_environment` is scored in
    shadow. With ``shadow``, that challenger is scored after each response
    and logged; its results are never returned. Each request is logged as one
    JSON line by ``logger`` (by default the ``credit_risk.requests`` logger,
    writing to standard output). Body size and per-client rate limits come
    from ``limits`` or, by default, from the environment; ``clock`` replaces
    the monotonic clock of the rate limiter in tests.
    """
    if bundle is None:
        bundle_id, bundle = bundle_from_environment()
        shadow = shadow or shadow_from_environment()
    app = FastAPI(title="Credit Risk Scoring", version=__version__)
    limits = limits or LimitConfig.from_environment()
    buckets = TokenBuckets(
        limits.rate_per_second,
        limits.burst,
        limits.max_clients,
        clock or time.monotonic,
    )
    # The last middleware added runs first: log, then rate, then size.
    app.add_middleware(BodySizeLimit, max_bytes=limits.max_body_bytes)
    app.add_middleware(RateLimit, buckets=buckets)
    app.add_middleware(
        RequestLogMiddleware, logger=logger or request_logger(), bundle_id=bundle_id
    )

    def _respond(
        applicants: list[ScoreRequest],
        request_ids: list[str],
        request: Request,
        background: BackgroundTasks,
    ) -> list[ScoreResponse]:
        raw = _raw(applicants)
        results = _score(bundle, raw, applicants)
        request.state.log_fields = {
            "n_applicants": len(results),
            "n_declined": sum(r.decision == "decline" for r in results),
        }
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
        request: Request,
        response: Response,
        background: BackgroundTasks,
        x_schema_version: str | None = Header(default=None),
    ) -> ScoreResponse:
        _negotiate(x_schema_version, response)
        rid = request.state.request_id
        return _respond([applicant], [rid], request, background)[0]

    @app.post("/score/batch", response_model=BatchResponse)
    def score_batch(
        batch: BatchRequest,
        request: Request,
        response: Response,
        background: BackgroundTasks,
        x_schema_version: str | None = Header(default=None),
    ) -> BatchResponse:
        _negotiate(x_schema_version, response)
        rid = request.state.request_id
        ids = [f"{rid}-{i}" for i in range(len(batch.applicants))]
        results = _respond(batch.applicants, ids, request, background)
        return BatchResponse(results=results)

    return app
