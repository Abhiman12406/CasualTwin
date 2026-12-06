"""FastAPI application factory, lifespan persistence setup, and router mounting."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import Settings
from backend.db import DatabaseManager
from backend.dependencies import get_service
from backend.routers import causal, recommend, simulate, telemetry
from backend.schemas import BenchmarkRunCreateRequest, HealthResponse
from backend.service import CausalTwinService

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the CausalTwin FastAPI application."""
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        db = DatabaseManager(duckdb_path=cfg.duckdb_path, sqlite_path=cfg.sqlite_path)
        db.initialize()
        service = CausalTwinService(db=db, allowed_dataset_dir=cfg.allowed_dataset_dir)
        app_instance.state.max_upload_bytes = cfg.max_upload_bytes
        if cfg.seed_default_run and not db.list_runs():
            service.create_benchmark_run(
                BenchmarkRunCreateRequest(
                    scenario_name="valve_stiction",
                    n_steps=300,
                    dt_seconds=1.0,
                    seed=cfg.default_seed,
                    auto_discover=True,
                ),
                run_id="demo-valve-stiction",
            )
        app_instance.state.db = db
        app_instance.state.service = service
        try:
            yield
        finally:
            db.close()

    app_instance = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Full-stack Continuous Causal Digital Twin Platform API",
        lifespan=lifespan,
    )

    app_instance.state.cors_origins = list(cfg.cors_origins)
    app_instance.state.cors_origin_regex = cfg.cors_origin_regex

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_origin_regex=cfg.cors_origin_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app_instance.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault(
                "Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"
            )
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app_instance.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(exc).__name__}: {exc}"},
        )

    @app_instance.get("/api/health", response_model=HealthResponse, tags=["health"])
    @app_instance.get("/health", response_model=HealthResponse, tags=["health"])
    def healthcheck(
        service: Annotated[CausalTwinService, Depends(get_service)],
    ) -> HealthResponse:
        duck_ok, sqlite_ok = service.db.is_connected
        return HealthResponse(
            status="ok",
            version=cfg.app_version,
            duckdb_connected=duck_ok,
            sqlite_connected=sqlite_ok,
        )

    app_instance.include_router(telemetry.router)
    app_instance.include_router(causal.router)
    app_instance.include_router(simulate.router)
    app_instance.include_router(recommend.router)
    return app_instance


app = create_app()
