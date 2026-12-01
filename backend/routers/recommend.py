"""Constrained minimal recourse and causal refutation/explanation endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from backend.dependencies import get_service, raise_http_for_service_error
from backend.schemas import (
    ExplainRequest,
    ExplainResponse,
    RecommendRequest,
    RecommendResponse,
)
from backend.service import (
    CausalTwinService,
    GraphNotFoundError,
    InvalidRequestError,
    RunNotFoundError,
)

router = APIRouter(tags=["recommend"])


@router.post("/api/recommend", response_model=RecommendResponse)
def recommend_actionable_recourse(
    payload: RecommendRequest,
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> RecommendResponse:
    """Recommend minimal controllable actuator intervention under safety constraints."""
    try:
        return service.recommend_recourse(payload)
    except (RunNotFoundError, GraphNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc


@router.post("/api/explain", response_model=ExplainResponse)
def explain_and_audit(
    payload: ExplainRequest,
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> ExplainResponse:
    """Generate natural-language diagnostics, placebo refutation, and E-value audit."""
    try:
        return service.explain_run(payload)
    except (RunNotFoundError, GraphNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc
