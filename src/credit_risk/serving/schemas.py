"""Request and response models of the scoring API.

The models are versioned as a whole by ``API_SCHEMA_VERSION``. Version
history:

* 1.0: applicant attributes, single and batch scoring.
* 1.1: optional ``application_id`` on each applicant, echoed in the response,
  and ``schema_version`` on every response.

See :mod:`credit_risk.serving.contract` for the compatibility rules.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

API_SCHEMA_VERSION = "1.1"


class Applicant(BaseModel):
    rev_util: float = Field(ge=0, description="Revolving utilization")
    age: float = Field(ge=18, le=120)
    late_30_59: int = Field(ge=0)
    debt_ratio: float = Field(ge=0)
    monthly_inc: float = Field(ge=0)
    open_credit: int = Field(ge=0)
    late_90: int = Field(ge=0)
    real_estate: int = Field(ge=0)
    late_60_89: int = Field(ge=0)
    dependents: int = Field(ge=0)


ATTRIBUTE_FIELDS: tuple[str, ...] = tuple(Applicant.model_fields)


class ScoreRequest(Applicant):
    application_id: str | None = Field(
        default=None,
        max_length=64,
        description="Client reference echoed in the response (since 1.1)",
    )


class Reason(BaseModel):
    code: str
    description: str
    contribution: float


class ScoreResponse(BaseModel):
    # Fields with defaults are always present in a response, so the published
    # schema lists them as required.
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    pd: float
    decision: str
    threshold: float
    reasons: list[Reason]
    application_id: str | None = None
    schema_version: str = API_SCHEMA_VERSION


class BatchRequest(BaseModel):
    applicants: list[ScoreRequest] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    results: list[ScoreResponse]
    schema_version: str = API_SCHEMA_VERSION
