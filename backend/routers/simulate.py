"""What-if Pearl do-calculus simulation and intervention audit log endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from backend.dependencies import get_service, raise_http_for_service_error
from backend.schemas import (
    InterventionAuditSchema,
    InterventionRequest,
    SimulationResponse,
)
from backend.service import (
    CausalTwinService,
    GraphNotFoundError,
    InvalidRequestError,
    RunNotFoundError,
)

router = APIRouter(tags=["simulate"])


@router.post("/api/simulate", response_model=SimulationResponse)
def simulate_what_if(
    payload: InterventionRequest,
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> SimulationResponse:
    """Run Pearl do-calculus Monte Carlo what-if simulation and log the audit entry."""
    try:
        return service.simulate_intervention(payload)
    except (RunNotFoundError, GraphNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc


@router.get("/api/audits/{run_id}", response_model=list[InterventionAuditSchema])
def list_intervention_audits(
    run_id: str,
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> list[InterventionAuditSchema]:
    """Return persisted intervention simulation & explanation audit logs for ``run_id``."""
    try:
        return service.list_audits(run_id)
    except (RunNotFoundError, GraphNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc
