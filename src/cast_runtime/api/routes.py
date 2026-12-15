"""HTTP REST API routes (/v1) for Cast Runtime."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import queue
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, Header, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.executor.engine import ExecutorEngine
from cast_runtime.models import (
    ArtifactKind,
    ProgressEvent,
    ReadinessStatus,
    TERMINAL_RUN_STATUSES,
    Workflow,
)
from cast_runtime.registry.schemas import (
    BackendManifest,
    ImplementationSpec,
    ModelPackageManifest,
    TaskManifest,
)

router = APIRouter(prefix="/v1")


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class PlanRequest(BaseModel):
    workflow: Workflow
    device: str | None = None


class RetryRequest(BaseModel):
    step_id: str
    overrides: dict[str, Any] | None = None


class ReconcileRequest(BaseModel):
    action: str = "probe"


class GCRequest(BaseModel):
    max_age_days: float | None = None
    max_size_bytes: int | None = None
    dry_run: bool = False


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _get_engine(request: Request) -> ExecutorEngine:
    return request.app.state.engine


def _serialize_impl(impl: ImplementationSpec) -> dict[str, Any]:
    return {
        "id": impl.id,
        "model_id": impl.model_id,
        "unit_id": impl.unit_id,
        "package_version": impl.package_version,
        "operation": impl.operation,
        "tasks": list(impl.tasks),
        "recipes": list(impl.recipes),
        "backend": impl.backend,
        "backend_version": impl.backend_version,
        "env_profile": impl.resolved_env_profile or impl.env_profile,
        "weight_variant": impl.weight_variant,
        "weight_revision": impl.weight_revision,
        "hardware_requirements": impl.hardware_requirements,
        "inputs": impl.inputs,
        "outputs": impl.outputs,
        "params": impl.params,
        "param_aliases": impl.param_aliases,
        "options": impl.options,
        "profiles": impl.profiles,
        "resource_estimate": impl.resource_estimate,
        "readiness": impl.readiness.value,
        "invalid_reason": impl.invalid_reason,
        "missing_resources": [m.model_dump(mode="json") for m in impl.missing_resources],
    }


def _serialize_model(pkg: ModelPackageManifest) -> dict[str, Any]:
    operations: dict[str, dict[str, Any]] = {}
    units_out: list[dict[str, Any]] = []
    for unit in pkg.units:
        operations.setdefault(
            unit.operation,
            {"inputs": unit.inputs, "outputs": unit.outputs},
        )
        units_out.append(
            {
                "unit_id": unit.unit_id,
                "operation": unit.operation,
                "backend": unit.backend,
                "backend_version": unit.backend_version,
                "env_profile": unit.env_profile,
                "hardware_requirements": unit.hardware_requirements,
                "inputs": unit.inputs,
                "outputs": unit.outputs,
                "params": unit.params,
                "options": unit.options,
                "weight_variants": list(unit.weight_variants.keys()),
            }
        )
    return {
        "model_id": pkg.model_id,
        "package_version": pkg.package_version,
        "description": pkg.description,
        "readiness": pkg.readiness.value,
        "invalid_reason": pkg.invalid_reason,
        "operations": operations,
        "units": units_out,
        "weights": {
            vid: w.model_dump(mode="json") for vid, w in pkg.weights.items()
        },
        "implementations": [_serialize_impl(i) for i in pkg.implementations],
    }


def _serialize_task(task: TaskManifest, valid_impls: list[ImplementationSpec]) -> dict[str, Any]:
    cands = [i for i in valid_impls if task.task_id in i.tasks]
    ready_count = sum(1 for i in cands if i.readiness == ReadinessStatus.READY)
    recipes_out = [
        {
            "recipe_id": r.recipe_id,
            "description": r.description,
            "colocate": r.colocate,
            "readiness": r.readiness.value,
            "invalid_reason": r.invalid_reason,
            "steps": [s.model_dump(mode="json") for s in r.steps],
            "outputs": r.outputs,
        }
        for r in task.recipes.values()
    ]
    return {
        "task_id": task.task_id,
        "mode": task.mode,
        "description": task.description,
        "readiness": task.readiness.value,
        "invalid_reason": task.invalid_reason,
        "inputs": task.inputs,
        "outputs": task.outputs,
        "params": task.params,
        "acceptance_rules": list(task.acceptance_rules),
        "recipes": recipes_out,
        "ready_candidate_count": ready_count,
        "candidates": [
            {
                "model_id": i.model_id,
                "unit_id": i.unit_id,
                "implementation_id": i.id,
                "weight_variant": i.weight_variant,
                "backend_id": i.backend,
                "readiness": i.readiness.value,
            }
            for i in cands
        ],
    }


def _serialize_backend(b: BackendManifest) -> dict[str, Any]:
    return {
        "backend_id": b.backend_id,
        "adapter": b.adapter,
        "engine_version": b.engine_version,
        "default_env_profile": b.default_env_profile,
        "hardware_requirements": b.hardware_requirements,
        "tools": b.tools,
        "capabilities": b.capabilities,
        "readiness": b.readiness.value,
        "invalid_reason": b.invalid_reason,
        "missing_resources": [m.model_dump(mode="json") for m in b.missing_resources],
    }


# ---------------------------------------------------------------------------
# Health & Capability Discovery
# ---------------------------------------------------------------------------


def _refresh_readiness(engine: ExecutorEngine) -> None:
    refresh = getattr(engine.registry, "refresh_readiness", None)
    if callable(refresh):
        refresh()


@router.get("/health")
def get_health(request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    return engine.get_health()


@router.get("/models")
def list_models(
    request: Request,
    ready_only: bool = Query(False),
) -> dict[str, Any]:
    engine = _get_engine(request)
    _refresh_readiness(engine)
    models = engine.registry.list_models(ready_only=ready_only)
    return {"models": [_serialize_model(m) for m in models]}


@router.get("/models/{model_id}")
def get_model(model_id: str, request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    _refresh_readiness(engine)
    pkg = engine.registry.get_model(model_id)
    if pkg is None:
        raise CastError(
            ErrorCode.NOT_FOUND,
            f"Model not found: {model_id}",
            details={"model_id": model_id},
        )
    return _serialize_model(pkg)


@router.get("/tasks")
def list_tasks(
    request: Request,
    ready_only: bool = Query(False),
) -> dict[str, Any]:
    engine = _get_engine(request)
    _refresh_readiness(engine)
    valid_impls = engine.registry.list_valid_implementations(ready_only=False)
    tasks = engine.registry.list_tasks(ready_only=ready_only)
    return {"tasks": [_serialize_task(t, valid_impls) for t in tasks]}


@router.get("/tasks/{task_id}")
def get_task(task_id: str, request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    _refresh_readiness(engine)
    task = engine.registry.get_task(task_id)
    if task is None:
        raise CastError(
            ErrorCode.NOT_FOUND,
            f"Task not found: {task_id}",
            details={"task_id": task_id},
        )
    valid_impls = engine.registry.list_valid_implementations(ready_only=False)
    return _serialize_task(task, valid_impls)


@router.get("/backends")
def list_backends(request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    _refresh_readiness(engine)
    backends = engine.registry.list_backends()
    return {"backends": [_serialize_backend(b) for b in backends]}


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


@router.post("/artifacts", status_code=201)
async def upload_artifact(
    request: Request,
    file: UploadFile = File(...),
    kind: str = Form(...),
    artifact_type: str | None = Form(None),
    metadata: str | None = Form(None),
    pinned: bool = Form(False),
) -> dict[str, Any]:
    engine = _get_engine(request)

    try:
        kind_enum = ArtifactKind(kind)
    except ValueError as exc:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Invalid artifact kind: {kind!r}",
            details={"allowed_kinds": [k.value for k in ArtifactKind]},
        ) from exc

    parsed_metadata: dict[str, Any] | None = None
    if metadata is not None and metadata.strip():
        try:
            loaded = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"metadata form field must be valid JSON: {exc}",
            ) from exc
        if not isinstance(loaded, dict):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                "metadata form field must be a JSON object.",
            )
        parsed_metadata = loaded

    orig_name = file.filename or f"upload.{kind_enum.value}"
    suffix = Path(orig_name).suffix.lower()
    engine.config.ensure_data_dirs()
    uploads_dir = engine.config.temp_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(uploads_dir), prefix="upload_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"payload{suffix}"
        data = await file.read()
        tmp_path.write_bytes(data)
        record = engine.upload_artifact(
            file_path=tmp_path,
            kind=kind_enum,
            artifact_type=artifact_type,
            metadata=parsed_metadata,
            pinned=pinned,
            suffix=suffix or None,
        )
    return record.model_dump(mode="json")


@router.get("/artifacts/{artifact_id}")
def get_artifact(artifact_id: str, request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    rec = engine.storage.require_artifact(artifact_id)
    return rec.model_dump(mode="json")


@router.get("/artifacts/{artifact_id}/content")
def download_artifact_content(artifact_id: str, request: Request) -> FileResponse:
    engine = _get_engine(request)
    rec = engine.storage.require_artifact(artifact_id)
    path = engine.storage.resolve_artifact_path(rec)
    if not path.is_file():
        raise CastError(
            ErrorCode.NOT_FOUND,
            f"Physical artifact file missing for {artifact_id}",
            details={"artifact_id": artifact_id},
        )
    media_type, _ = mimetypes.guess_type(str(path))
    return FileResponse(
        path=str(path),
        media_type=media_type or "application/octet-stream",
        filename=f"{rec.artifact_id}{path.suffix}",
    )


# ---------------------------------------------------------------------------
# Planning, Runs, SSE Events, Cancel, Retry, Reconcile, Queue & GC
# ---------------------------------------------------------------------------


@router.post("/plans")
def create_plan(body: PlanRequest, request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    plan = engine.plan_workflow(body.workflow, device=body.device)
    return plan.model_dump(mode="json")


@router.post("/runs")
def submit_run(
    workflow: Workflow,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    engine = _get_engine(request)
    run, created = engine.submit_run(workflow, idempotency_key=idempotency_key)
    status_code = 202 if created else 200
    return JSONResponse(status_code=status_code, content=run.model_dump(mode="json"))


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request) -> dict[str, Any]:
    # Always returns HTTP 200 for existing runs; async execution errors live inside `error`.
    engine = _get_engine(request)
    run = engine.get_run(run_id)
    return run.model_dump(mode="json")


@router.get("/runs/{run_id}/events")
async def stream_run_events(run_id: str, request: Request) -> StreamingResponse:
    engine = _get_engine(request)
    # Verify run exists before opening stream (raises 404 NOT_FOUND otherwise)
    engine.get_run(run_id)
    sub = engine.subscribe_events(run_id)

    def _format_sse(event: ProgressEvent) -> str:
        return f"event: {event.event_type}\ndata: {event.model_dump_json()}\n\n"

    async def _event_generator() -> AsyncIterator[str]:
        try:
            current = engine.get_run(run_id)
            initial = ProgressEvent(
                run_id=run_id,
                event_type="run_status",
                message=f"Run status: {current.status.value}",
                payload={"status": current.status.value},
            )
            yield _format_sse(initial)

            if current.status in TERMINAL_RUN_STATUSES:
                done = ProgressEvent(
                    run_id=run_id,
                    event_type="done",
                    message=f"Run finished with status {current.status.value}",
                    payload={"status": current.status.value},
                )
                yield _format_sse(done)
                return

            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.to_thread(sub.get, True, 0.5)
                except queue.Empty:
                    # Check whether run reached a terminal state without an event on this sub
                    latest = engine.get_run(run_id)
                    if latest.status in TERMINAL_RUN_STATUSES:
                        done = ProgressEvent(
                            run_id=run_id,
                            event_type="done",
                            message=f"Run finished with status {latest.status.value}",
                            payload={"status": latest.status.value},
                        )
                        yield _format_sse(done)
                        break
                    yield ": keepalive\n\n"
                    continue

                if ev is None:
                    break
                yield _format_sse(ev)
                if ev.event_type == "done":
                    break
        finally:
            engine.unsubscribe_events(run_id, sub)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request) -> JSONResponse:
    engine = _get_engine(request)
    run, already_cancelled = engine.cancel_run(run_id)
    status_code = 200 if already_cancelled else 202
    return JSONResponse(status_code=status_code, content=run.model_dump(mode="json"))


@router.post("/runs/{run_id}/retry", status_code=202)
def retry_run_step(run_id: str, body: RetryRequest, request: Request) -> JSONResponse:
    engine = _get_engine(request)
    new_run = engine.retry_step(run_id, body.step_id, overrides=body.overrides)
    return JSONResponse(status_code=202, content=new_run.model_dump(mode="json"))


@router.post("/runs/{run_id}/reconcile")
def reconcile_run(run_id: str, body: ReconcileRequest, request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    return engine.reconcile_run(run_id, body.action)


@router.get("/queue")
def get_queue(request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    q_snap = engine.get_queue_snapshot()
    hw_snap = engine.get_hardware_snapshot()
    payload = q_snap.model_dump(mode="json")
    payload["hardware"] = hw_snap.model_dump(mode="json")
    return payload


@router.post("/gc")
def run_gc(body: GCRequest, request: Request) -> dict[str, Any]:
    engine = _get_engine(request)
    return engine.run_gc(
        max_age_days=body.max_age_days,
        max_size_bytes=body.max_size_bytes,
        dry_run=body.dry_run,
    )
