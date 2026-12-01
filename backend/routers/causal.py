"""Causal discovery and DAG retrieval endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from backend.dependencies import get_service, raise_http_for_service_error
from backend.schemas import CausalGraphResponse, DiscoveryRequest
from backend.service import (
    CausalTwinService,
    GraphNotFoundError,
    InvalidRequestError,
    RunNotFoundError,
)

router = APIRouter(tags=["causal"])


@router.post("/api/discover", response_model=CausalGraphResponse)
def discover_causal_graph(
    payload: DiscoveryRequest,
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> CausalGraphResponse:
    """Discover a dynamic time-lagged causal DAG and fit the run's SCM."""
    try:
        return service.discover_graph(payload)
    except (RunNotFoundError, GraphNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc


@router.get("/api/graph/{run_id}", response_model=CausalGraphResponse)
def get_causal_graph(
    run_id: str,
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> CausalGraphResponse:
    """Return the latest persisted causal DAG snapshot for ``run_id``."""
    try:
        return service.get_graph(run_id)
    except (RunNotFoundError, GraphNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc
