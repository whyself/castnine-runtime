"""Pluggable runtime scheduling policy contract.

Defines the pure Protocol and immutable decision/context data structures between
the executor host loop and any scheduling policy implementation (Demo static rules,
optimizers, or reasoning agents). Contains NO scheduling heuristics.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from cast_runtime.errors import ErrorPayload
from cast_runtime.models import (
    FrozenStep,
    ReadOnlyContextSnapshot,
    ToolCall,
    ToolResult,
    ToolStatus,
)


class WakeupEvent(str, Enum):
    """The 5 canonical wakeup events driving the executor main loop."""

    RUN_QUEUED = "run_queued"
    TOOL_SUCCEEDED = "tool_succeeded"
    TOOL_FAILED = "tool_failed"
    CANCEL_REQUESTED = "cancel_requested"
    PERIODIC_CHECK = "periodic_check"


class DecisionKind(str, Enum):
    NOOP = "noop"
    SELECT_STEP = "select_step"
    TOOL_CALL = "tool_call"
    COMPLETE_STEP = "complete_step"
    FAIL_STEP = "fail_step"
    MARK_UNKNOWN = "mark_unknown"


class StepToolEvent(BaseModel):
    """Immutable record of one completed atomic tool invocation within a step."""

    call_id: str
    tool: str
    worker_id: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    status: ToolStatus
    result: dict[str, Any] | None = None
    error: ErrorPayload | None = None
    duration_ms: int = 0
    is_control: bool = False


class ActiveStepProgress(BaseModel):
    """Read-only snapshot of an active or cancelling step's objective runtime state."""

    run_id: str
    step_id: str
    frozen_step: FrozenStep
    resolved_input_paths: dict[str, str] = Field(default_factory=dict)
    resolved_input_handles: dict[str, str] = Field(default_factory=dict)
    bound_worker_id: str | None = None
    output_dir: str = ""
    worker_id: str | None = None
    active_call_id: str | None = None
    external_job_id: str | None = None
    client_id: str | None = None
    cold_load_ms: int = 0
    infer_ms: int = 0
    remaining_timeout_sec: float = 1800.0
    tool_history: list[StepToolEvent] = Field(default_factory=list)
    control_history: list[StepToolEvent] = Field(default_factory=list)


class SchedulingContext(BaseModel):
    """Read-only context passed into SchedulingPolicy.decide on every loop step."""

    event: WakeupEvent
    snapshot: ReadOnlyContextSnapshot
    target_device: str
    gpu_token_held: bool = False
    gpu_token_owner: tuple[str, str] | None = None
    active_step: ActiveStepProgress | None = None
    in_flight_tool: ToolCall | None = None
    in_flight_control_tools: list[ToolCall] = Field(default_factory=list)
    cancelling_steps: list[ActiveStepProgress] = Field(default_factory=list)
    ready_frozen_steps: dict[str, FrozenStep] = Field(default_factory=dict)
    cache_hit_step_keys: list[str] = Field(default_factory=list)
    inproc_priority_step_keys: list[str] = Field(default_factory=list)
    protected_worker_ids: list[str] = Field(default_factory=list)
    declared_tools: list[dict[str, Any]] = Field(default_factory=list)
    history: list[StepToolEvent] = Field(default_factory=list)
    last_tool_result: ToolResult | None = None
    idle_sec: float = 0.0
    idle_timeout_sec: int = 300


class SchedulingDecision(BaseModel):
    """Single atomic recommendation produced by a SchedulingPolicy."""

    kind: DecisionKind
    reason: str = ""
    selected_run_id: str | None = None
    selected_step_id: str | None = None
    tool_call: ToolCall | None = None
    candidate_outputs: dict[str, str] | None = None
    candidate_inproc_handles: dict[str, dict[str, Any]] | None = None
    error: ErrorPayload | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class SchedulingPolicy(Protocol):
    """Pluggable runtime scheduling policy interface.

    Policies inspect only read-only snapshots, tool declarations, and tool execution
    history, proposing at most one atomic decision per wakeup. Hard validation,
    single-GPU token enforcement, tool execution, artifact verification, and
    persistence remain strictly inside ExecutorEngine.
    """

    def decide(self, ctx: SchedulingContext) -> SchedulingDecision:
        ...
