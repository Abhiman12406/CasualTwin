"""Telemetry, dataset catalog, run creation, and live WebSocket streaming endpoints."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)

from backend.dependencies import get_service, raise_http_for_service_error
from backend.schemas import (
    BenchmarkRunCreateRequest,
    DatasetInfo,
    DatasetLoadRequest,
    RunSummary,
    TelemetryResponse,
)
from backend.service import CausalTwinService, InvalidRequestError, RunNotFoundError

router = APIRouter(tags=["telemetry"])


@router.get("/api/datasets", response_model=list[DatasetInfo])
def list_datasets(
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> list[DatasetInfo]:
    """List built-in dataset connectors and channel metadata."""
    return service.list_datasets()


@router.get("/api/runs", response_model=list[RunSummary])
def list_runs(
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> list[RunSummary]:
    """List all persisted telemetry runs ordered newest-first."""
    return service.list_runs()


@router.get("/api/runs/{run_id}", response_model=RunSummary)
def get_run(
    run_id: str,
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> RunSummary:
    """Return metadata for a single persisted run."""
    try:
        return service.get_run(run_id)
    except (RunNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc


@router.post(
    "/api/runs/benchmark",
    response_model=RunSummary,
    status_code=status.HTTP_201_CREATED,
)
def create_benchmark_run(
    payload: BenchmarkRunCreateRequest,
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> RunSummary:
    """Generate and persist a synthetic cyber-physical benchmark run."""
    try:
        return service.create_benchmark_run(payload)
    except (RunNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc


@router.post(
    "/api/runs/load",
    response_model=RunSummary,
    status_code=status.HTTP_201_CREATED,
)
def load_dataset_run(
    payload: DatasetLoadRequest,
    service: Annotated[CausalTwinService, Depends(get_service)],
) -> RunSummary:
    """Load a benchmark dataset (synthetic, TEP, C-MAPSS, SWaT) into DuckDB/SQLite."""
    try:
        return service.load_dataset_run(payload)
    except (RunNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc


@router.post(
    "/api/runs/upload",
    response_model=RunSummary,
    status_code=status.HTTP_201_CREATED,
)
async def upload_custom_run(
    request: Request,
    service: Annotated[CausalTwinService, Depends(get_service)],
    file: Annotated[UploadFile, File(...)],
    scenario_name: Annotated[str, Form()] = "custom_upload",
    target_var: Annotated[str, Form()] = "Failure_Risk",
    timestamp_col: Annotated[str, Form()] = "timestamp",
    column_roles_json: Annotated[str | None, Form()] = None,
) -> RunSummary:
    """Ingest user-uploaded CSV or JSON telemetry into DuckDB and SQLite."""
    max_bytes = getattr(request.app.state, "max_upload_bytes", 10 * 1024 * 1024)
    chunks: list[bytes] = []
    total_size = 0
    while chunk := await file.read(1024 * 1024):
        total_size += len(chunk)
        if total_size > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(chunk)
    raw_bytes = b"".join(chunks)
    roles: dict[str, str] | None = None
    if column_roles_json:
        try:
            parsed = json.loads(column_roles_json)
            if not isinstance(parsed, dict):
                raise ValueError("column_roles_json must be a JSON object.")
            roles = {str(k): str(v) for k, v in parsed.items()}
        except Exception as exc:
            raise raise_http_for_service_error(
                InvalidRequestError(f"Invalid column_roles_json: {exc}")
            ) from exc

    try:
        return service.upload_custom_run(
            filename=file.filename or "upload.csv",
            raw_bytes=raw_bytes,
            scenario_name=scenario_name,
            target_var=target_var,
            timestamp_col=timestamp_col,
            column_roles=roles,
        )
    except (RunNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc


@router.get("/api/telemetry/{run_id}", response_model=TelemetryResponse)
def get_telemetry(
    run_id: str,
    service: Annotated[CausalTwinService, Depends(get_service)],
    start_s: Annotated[float | None, Query(ge=0.0)] = None,
    end_s: Annotated[float | None, Query(ge=0.0)] = None,
    channels: Annotated[str | None, Query()] = None,
    limit: Annotated[int | None, Query(ge=1, le=20000)] = None,
) -> TelemetryResponse:
    """Query persisted multivariate telemetry and discrete events for ``run_id``."""
    channel_list = [c.strip() for c in channels.split(",") if c.strip()] if channels else None
    try:
        return service.get_telemetry(
            run_id=run_id,
            start_s=start_s,
            end_s=end_s,
            channels=channel_list,
            limit=limit,
        )
    except (RunNotFoundError, InvalidRequestError) as exc:
        raise raise_http_for_service_error(exc) from exc


@router.websocket("/ws/stream/{run_id}")
async def stream_telemetry(
    websocket: WebSocket,
    run_id: str,
    interval_ms: int = 120,
    start_idx: int = 0,
    step_size: int = 1,
    max_frames: int | None = None,
) -> None:
    """Stream replay telemetry frames for ``run_id`` over WebSocket."""
    origin = websocket.headers.get("origin")
    allowed_origins = getattr(websocket.app.state, "cors_origins", [])
    origin_regex = getattr(websocket.app.state, "cors_origin_regex", None)
    origin_allowed = (
        not origin
        or "*" in allowed_origins
        or origin in allowed_origins
        or (origin_regex is not None and re.fullmatch(origin_regex, origin) is not None)
    )
    if not origin_allowed:
        await websocket.close(code=1008, reason="Origin not allowed")
        return

    service = get_service(websocket)
    await websocket.accept()

    try:
        telemetry = service.get_telemetry(run_id=run_id)
    except RunNotFoundError as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close(code=4404, reason="Run not found")
        return

    points = telemetry.points
    safe_start = max(0, start_idx)
    safe_step = max(1, min(step_size, 1000))
    safe_max_frames = min(max_frames, 20000) if max_frames is not None else 20000
    delay_s = max(0.0, min(interval_ms, 5000) / 1000.0)
    events_by_bucket: dict[int, list[dict[str, float | str]]] = {}
    for ev in telemetry.events:
        bucket = int(round(ev.timestamp_s))
        events_by_bucket.setdefault(bucket, []).append(
            {
                "timestamp_s": ev.timestamp_s,
                "event_type": ev.event_type,
                "severity": ev.severity,
            }
        )

    sent = 0
    try:
        for idx in range(safe_start, len(points), safe_step):
            if sent >= safe_max_frames:
                break
            pt = points[idx]
            frame_events = events_by_bucket.get(int(round(pt.timestamp_s)), [])
            await websocket.send_json(
                {
                    "type": "telemetry_frame",
                    "run_id": run_id,
                    "index": idx,
                    "total_frames": len(points),
                    "timestamp_s": pt.timestamp_s,
                    "values": pt.values,
                    "events": frame_events,
                }
            )
            sent += 1
            if delay_s > 0.0:
                await asyncio.sleep(delay_s)

        await websocket.send_json(
            {
                "type": "stream_complete",
                "run_id": run_id,
                "frames_sent": sent,
            }
        )
        await websocket.close(code=1000)
    except WebSocketDisconnect:
        return
