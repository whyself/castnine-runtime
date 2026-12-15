"""FastAPI application factory, lifecycle management, and unified error mapping."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from cast_runtime.api.routes import router as v1_router
from cast_runtime.config import RuntimeConfig, load_runtime_config
from cast_runtime.errors import CastError, ErrorCode, ErrorPayload
from cast_runtime.executor.engine import ExecutorEngine
from cast_runtime.planner.planner import Planner
from cast_runtime.registry.puller import ResourcePuller
from cast_runtime.registry.registry import CapabilityRegistry
from cast_runtime.storage.store import StorageManager
from cast_runtime.workers.probe import HardwareProbe
from cast_runtime.workers.process_manager import ProcessManager
from cast_runtime.workers.registry_tools import ToolDispatcher


def build_default_engine(config: RuntimeConfig | None = None) -> ExecutorEngine:
    """Assemble the default single-host ExecutorEngine from RuntimeConfig."""
    cfg = config or load_runtime_config()
    cfg.ensure_data_dirs()
    storage = StorageManager(cfg)
    registry = CapabilityRegistry(cfg)
    puller = ResourcePuller(cfg, registry)
    planner = Planner(registry, storage=storage)
    process_manager = ProcessManager(cfg)
    dispatcher = ToolDispatcher(cfg, process_manager=process_manager)
    probe = HardwareProbe(device_id=cfg.device, worker_provider=process_manager.list_alive_workers)
    return ExecutorEngine(
        config=cfg,
        storage=storage,
        registry=registry,
        planner=planner,
        dispatcher=dispatcher,
        probe=probe,
        puller=puller,
    )


def create_app(
    config: RuntimeConfig | None = None,
    *,
    engine: ExecutorEngine | None = None,
    manage_engine_lifecycle: bool = True,
) -> FastAPI:
    """Create the Cast Runtime FastAPI application with unified error handlers."""
    resolved_engine = engine or build_default_engine(config)
    resolved_config = resolved_engine.config

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if manage_engine_lifecycle:
            resolved_engine.start()
        try:
            yield
        finally:
            if manage_engine_lifecycle:
                resolved_engine.stop(terminate_workers=True)

    app = FastAPI(
        title="Cast Runtime Local Service",
        version="0.1.0",
        lifespan=_lifespan,
    )
    app.state.engine = resolved_engine
    app.state.config = resolved_config
    app.state.registry = resolved_engine.registry
    app.state.storage = resolved_engine.storage

    @app.exception_handler(CastError)
    async def _handle_cast_error(_request: Request, exc: CastError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        payload = ErrorPayload(
            code=ErrorCode.INVALID_INPUT,
            message="Request payload validation failed.",
            hint="Check required fields, types, and workflow schema.",
            retryable=False,
            details={"errors": exc.errors()},
        )
        return JSONResponse(status_code=400, content=payload.model_dump(mode="json"))

    app.include_router(v1_router)
    return app
