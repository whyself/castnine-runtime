"""Shared core data contracts for Cast Runtime."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cast_runtime.errors import ErrorPayload


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(data: Any) -> str:
    return sha256_bytes(canonical_json(data).encode("utf-8"))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


class RunStatus(str, Enum):
    PULLING = "pulling"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


TERMINAL_RUN_STATUSES: frozenset[RunStatus] = frozenset(
    {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}
)
NON_TERMINAL_RUN_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.PULLING,
        RunStatus.QUEUED,
        RunStatus.RUNNING,
        RunStatus.CANCELLING,
        RunStatus.UNKNOWN,
    }
)


class StepStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


TERMINAL_STEP_STATUSES: frozenset[StepStatus] = frozenset(
    {
        StepStatus.SUCCEEDED,
        StepStatus.FAILED,
        StepStatus.SKIPPED,
        StepStatus.CANCELLED,
    }
)


class StepKind(str, Enum):
    MODEL = "model"
    TASK = "task"
    WORKFLOW = "workflow"


class ArtifactKind(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    MASK = "mask"
    TENSOR = "tensor"
    TEXT = "text"
    JSON = "json"


class ReadinessStatus(str, Enum):
    READY = "ready"
    AVAILABLE = "available"
    INVALID = "invalid"


class ToolStatus(str, Enum):
    OK = "ok"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Declarative Workflow (immutable caller request)
# ---------------------------------------------------------------------------


class QualityConstraints(BaseModel):
    model_config = ConfigDict(extra="allow")

    preference: str = "balanced"  # quality | balanced | speed
    preserve_frame_count: bool | None = None
    min_scale: float | None = None


class BudgetConstraints(BaseModel):
    model_config = ConfigDict(extra="allow")

    max_vram_mib: int | None = None
    max_host_ram_mib: int | None = None
    max_parallel_steps: int = 1
    timeout_sec: int | None = None


class StepSpec(BaseModel):
    step_id: str
    kind: StepKind | None = None
    # Selectors depending on step form:
    # - task: task (+ optional recipe, model, backend, unit_id, weight_variant, implementation_id)
    # - model: model + operation (+ optional backend, unit_id, weight_variant, implementation_id)
    # - workflow: inline nested steps (+ outputs mapping, optional colocate)
    model: str | None = None
    operation: str | None = None
    unit_id: str | None = None
    weight_variant: str | None = None
    implementation_id: str | None = None
    task: str | None = None
    recipe: str | None = None
    backend: str | None = None
    profile: str | None = None
    steps: list[StepSpec] | None = None
    outputs: dict[str, dict[str, str]] = Field(default_factory=dict)
    colocate: Literal["none", "in_process"] = "none"
    inputs: dict[str, str | dict[str, str]] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    reuse_cache: bool = True
    acceptance: list[str] = Field(default_factory=list)

    def resolved_kind(self) -> StepKind:
        if self.kind is not None:
            return self.kind
        if self.steps is not None:
            return StepKind.WORKFLOW
        if self.task:
            return StepKind.TASK
        if self.model:
            return StepKind.MODEL
        return StepKind.TASK


StepSpec.model_rebuild()


class Workflow(BaseModel):
    workflow_id: str | None = None
    request_version: int = 1
    steps: list[StepSpec]
    auto_pull: bool = False
    quality: QualityConstraints = Field(default_factory=QualityConstraints)
    budget: BudgetConstraints = Field(default_factory=BudgetConstraints)

    def normalized_hash(self) -> str:
        payload = self.model_dump(mode="json")
        if self.workflow_id is None or "workflow_id" not in self.model_fields_set:
            payload.pop("workflow_id", None)
        return sha256_json(payload)

    def with_assigned_workflow_id(self) -> Workflow:
        if self.workflow_id is not None:
            return self
        return self.model_copy(update={"workflow_id": new_id("wf")})


# ---------------------------------------------------------------------------
# ExecutionPlan (immutable frozen recipe produced by Planner)
# ---------------------------------------------------------------------------


class MissingResource(BaseModel):
    resource_type: Literal["env_profile", "weight_file", "engine_source"]
    resource_id: str
    env_profile_id: str | None = None
    target_path: str | None = None
    pullable: bool = True
    reason: str = ""
    source: dict[str, Any] = Field(default_factory=dict)


class FrozenStep(BaseModel):
    step_id: str
    kind: StepKind
    depends_on: list[str] = Field(default_factory=list)
    model_id: str  # "<model_id>" or "comfyui-workflow" for passthrough graphs
    package_version: str
    unit_id: str = ""
    implementation_id: str  # "<unit_id>:<weight_variant>" or "comfyui-workflow@comfyui"
    operation: str | None = None
    weight_variant: str | None = None
    task: str | None = None
    recipe: str | None = None
    colocate_group: str | None = None
    backend_id: str
    env_profile_id: str
    env_lock_hash: str
    weight_revision: str  # "none" when weightless or passthrough
    config_or_template_hash: str
    worker_config_hash: str
    instance_fingerprint: str
    target_device: str
    seed: int | None = None
    launch_args: dict[str, Any] = Field(default_factory=dict)
    init_options: dict[str, Any] = Field(default_factory=dict)
    effective_params: dict[str, Any] = Field(default_factory=dict)
    param_aliases: dict[str, str] = Field(default_factory=dict)
    bound_resources: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, str | dict[str, str]] = Field(default_factory=dict)
    input_delivery: dict[str, Literal["artifact", "in_process"]] = Field(default_factory=dict)
    input_specs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    output_specs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    output_delivery: dict[str, Literal["artifact", "in_process", "both"]] = Field(default_factory=dict)
    acceptance_spec: dict[str, Any] = Field(default_factory=dict)
    reuse_cache: bool = True
    resource_estimate: dict[str, Any] | None = None


class CandidateDiagnostic(BaseModel):
    step_id: str
    model_id: str
    implementation_id: str
    backend_id: str
    status: str  # selected | candidate | rejected
    reason: str = ""


class ExecutionPlan(BaseModel):
    plan_id: str = Field(default_factory=lambda: new_id("plan"))
    workflow_hash: str
    target_device: str
    device_name: str = ""
    auto_pull: bool = False
    missing_resources: list[MissingResource] = Field(default_factory=list)
    steps: list[FrozenStep]
    diagnostics: list[CandidateDiagnostic] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)

    def get_step(self, step_id: str) -> FrozenStep:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        raise KeyError(f"Step {step_id!r} not found in plan {self.plan_id}")


# ---------------------------------------------------------------------------
# Backend & Process Tool Envelope + Progress Event
# ---------------------------------------------------------------------------


class ToolCall(BaseModel):
    call_id: str = Field(default_factory=lambda: new_id("call"))
    tool: str
    worker_id: str | None = None
    run_id: str | None = None
    step_id: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    timeout_sec: float = 1800.0


class ToolResult(BaseModel):
    call_id: str
    tool: str
    worker_id: str | None = None
    status: ToolStatus
    duration_ms: int = 0
    result: dict[str, Any] | None = None
    error: ErrorPayload | None = None


class ProgressEvent(BaseModel):
    run_id: str
    step_id: str | None = None
    event_type: str = "progress"  # progress | pulling | step_status | run_status | done
    current: int | None = None
    total: int | None = None
    message: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Hardware, Worker & Queue Read-Only Snapshots
# ---------------------------------------------------------------------------


class AliveWorkerInfo(BaseModel):
    worker_id: str
    backend_id: str
    env_profile_id: str
    worker_config_hash: str
    pid: int
    endpoint: str = ""
    loaded_fingerprint: str | None = None
    state: str = "idle"  # idle | busy | starting | stopping
    started_at: str = ""
    last_active_at: str = ""


class HardwareSnapshot(BaseModel):
    sampled_at: str = Field(default_factory=utc_now_iso)
    device_id: str = "cuda:0"
    device_name: str = "unknown"
    compute_capability: str | None = None
    vram_total_mib: int | None = None
    vram_used_mib: int | None = None
    vram_free_mib: int | None = None
    host_ram_total_mib: int | None = None
    host_ram_available_mib: int | None = None
    alive_workers: list[AliveWorkerInfo] = Field(default_factory=list)


class QueuedStepView(BaseModel):
    run_id: str
    step_id: str
    status: StepStatus
    model_id: str
    implementation_id: str
    backend_id: str
    env_profile_id: str
    worker_config_hash: str
    instance_fingerprint: str
    depends_on: list[str] = Field(default_factory=list)
    successors: list[str] = Field(default_factory=list)
    queued_at: str | None = None
    wait_sec: float = 0.0
    priority: int = 0


class QueueSnapshot(BaseModel):
    sampled_at: str = Field(default_factory=utc_now_iso)
    device_frozen: bool = False
    frozen_by_run_id: str | None = None
    running_steps: list[QueuedStepView] = Field(default_factory=list)
    ready_steps: list[QueuedStepView] = Field(default_factory=list)
    pending_steps: list[QueuedStepView] = Field(default_factory=list)
    queued_run_ids: list[str] = Field(default_factory=list)
    pulling_run_ids: list[str] = Field(default_factory=list)
    alive_workers: list[AliveWorkerInfo] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Persistent Table Records (matching docs/reference/storage-schema.md)
# ---------------------------------------------------------------------------


class ArtifactRecord(BaseModel):
    artifact_id: str
    kind: ArtifactKind
    artifact_type: str
    file_path: str
    sha256: str
    size_bytes: int
    pinned: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_run_id: str | None = None
    source_step_id: str | None = None
    source_port: str | None = None
    upstream_config_hash: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class StepRecord(BaseModel):
    run_id: str
    step_id: str
    depends_on: list[str] = Field(default_factory=list)
    status: StepStatus
    model_id: str
    implementation_id: str
    backend_id: str
    env_profile_id: str
    worker_config_hash: str
    instance_fingerprint: str
    cache_hit: bool = False
    external_job_id: str | None = None
    inputs: dict[str, str] | None = None
    outputs: dict[str, str] | None = None
    effective_params: dict[str, Any] = Field(default_factory=dict)
    error: ErrorPayload | None = None
    queued_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class RunRecord(BaseModel):
    run_id: str
    idempotency_key: str | None = None
    request_hash: str
    parent_run_id: str | None = None
    status: RunStatus
    workflow: Workflow
    plan: ExecutionPlan
    error: ErrorPayload | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    steps: list[StepRecord] = Field(default_factory=list)


class StepCacheRecord(BaseModel):
    cache_key: str
    model_id: str
    implementation_id: str
    package_version: str
    weight_revision: str
    env_lock_hash: str
    outputs: dict[str, str]
    hit_count: int = 0
    created_at: str = Field(default_factory=utc_now_iso)
    last_hit_at: str | None = None


class ExecutionRecord(BaseModel):
    record_id: str = Field(default_factory=lambda: new_id("rec"))
    run_id: str
    step_id: str
    device_name: str
    backend_id: str
    model_id: str
    package_version: str
    implementation_id: str
    weight_revision: str
    env_lock_hash: str
    instance_fingerprint: str
    effective_params: dict[str, Any] = Field(default_factory=dict)
    output_hashes: dict[str, str] | None = None
    status: Literal["succeeded", "failed", "cancelled"]
    cache_hit: bool = False
    cold_load_ms: int | None = None
    infer_ms: int | None = None
    transfer_ms: int | None = None
    peak_vram_mib: int | None = None
    peak_host_ram_mib: int | None = None
    quality_metrics: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class ReadOnlyContextSnapshot(BaseModel):
    registry_summary: dict[str, Any] = Field(default_factory=dict)
    hardware_snapshot: HardwareSnapshot = Field(default_factory=HardwareSnapshot)
    queue_snapshot: QueueSnapshot = Field(default_factory=QueueSnapshot)
    history_records: list[ExecutionRecord] = Field(default_factory=list)
