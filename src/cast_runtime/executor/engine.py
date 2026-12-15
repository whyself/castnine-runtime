"""Event-driven ExecutorEngine host loop, verification, caching, cancellation, reconcile, retry & GC.

Strictly decoupled from scheduling heuristics: all scheduling decisions are delegated to an
injected SchedulingPolicy (defaulting to StaticSchedulingPolicy). ExecutorEngine enforces:
- Single-GPU execution token across load/submit -> finish/cleanup
- Hard tool call validation, output-path containment, & concurrent control tool dispatch
- Safe uncertain-execution handling (terminate worker or freeze device as `unknown`)
- Pre-queue async `pulling` gate with real-time cancellation hook
- Step-level `step_cache` lookup, integrity verification, and write-back
- Atomic multi-output mechanical verification -> read-only publish -> single SQLite transaction
- Explicit failure propagation, cancellation race immunity, `unknown` device freeze/reconcile,
  single-step explicit retry, GC mutex, and SSE event pub-sub.
"""

from __future__ import annotations

import inspect
import logging
import queue
import shutil
import stat
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode, ErrorPayload
from cast_runtime.executor.policy import (
    ActiveStepProgress,
    DecisionKind,
    SchedulingContext,
    SchedulingDecision,
    SchedulingPolicy,
    StepToolEvent,
    WakeupEvent,
)
from cast_runtime.executor.queue import WorkflowQueue
from cast_runtime.executor.static_policy import StaticSchedulingPolicy
from cast_runtime.executor.verifier import (
    VerifiedOutput,
    verify_cached_outputs,
    verify_step_outputs,
    verify_upload,
)
from cast_runtime.models import (
    ArtifactKind,
    ArtifactRecord,
    ExecutionPlan,
    ExecutionRecord,
    FrozenStep,
    HardwareSnapshot,
    NON_TERMINAL_RUN_STATUSES,
    ProgressEvent,
    QueueSnapshot,
    ReadOnlyContextSnapshot,
    RunRecord,
    RunStatus,
    StepCacheRecord,
    StepKind,
    StepRecord,
    StepSpec,
    StepStatus,
    TERMINAL_RUN_STATUSES,
    TERMINAL_STEP_STATUSES,
    ToolCall,
    ToolResult,
    ToolStatus,
    Workflow,
    new_id,
    sha256_json,
    utc_now_iso,
)
from cast_runtime.planner.planner import Planner
from cast_runtime.registry.puller import ResourcePuller
from cast_runtime.registry.registry import CapabilityRegistry
from cast_runtime.storage.store import (
    PendingOutputArtifact,
    StorageManager,
    compute_step_cache_key,
)
from cast_runtime.workers.probe import HardwareProbe
from cast_runtime.workers.registry_tools import PROCESS_TOOLS, ToolDispatcher

logger = logging.getLogger(__name__)

CONTROL_TOOLS: frozenset[str] = frozenset(
    {"diffusers_cancel", "comfyui_interrupt", "worker_probe", "worker_terminate"}
)
_ALLOWED_RETRY_OVERRIDE_KEYS: frozenset[str] = frozenset({"params", "options", "quality", "budget"})


def _rmtree_safe(path: Path) -> None:
    if not path.exists():
        return

    def _onerror(func: Any, target: str, _exc: Any) -> None:
        try:
            Path(target).chmod(stat.S_IWRITE | stat.S_IREAD)
            func(target)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_onerror)


def _compute_idempotent_request_hash(workflow: Workflow) -> str:
    """Exclude auto-generated workflow_id when caller omitted it so replays stay idempotent."""
    dumped = workflow.model_dump(mode="json")
    if workflow.workflow_id is None or "workflow_id" not in workflow.model_fields_set:
        dumped.pop("workflow_id", None)
    return sha256_json(dumped)


@dataclass
class _RuntimeStepState:
    progress: ActiveStepProgress
    temp_dir: Path
    input_artifacts: dict[str, ArtifactRecord]
    cache_key: str
    device_name: str
    deadline_mono: float
    started_mono: float = field(default_factory=time.monotonic)
    peak_vram_mib: int | None = None
    peak_host_ram_mib: int | None = None
    in_flight_call: ToolCall | None = None
    cancel_stop_confirmed: bool = False
    uncertain_worker_id: str | None = None
    uncertain_error: ErrorPayload | None = None
    must_freeze_unknown: bool = False


class EventBus:
    """Thread-safe per-run pub-sub hub powering GET /runs/{run_id}/events SSE streams."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subs: dict[str, list[queue.Queue[ProgressEvent | None]]] = {}

    def subscribe(self, run_id: str) -> queue.Queue[ProgressEvent | None]:
        q: queue.Queue[ProgressEvent | None] = queue.Queue()
        with self._lock:
            self._subs.setdefault(run_id, []).append(q)
        return q

    def unsubscribe(self, run_id: str, q: queue.Queue[ProgressEvent | None]) -> None:
        with self._lock:
            lst = self._subs.get(run_id)
            if lst and q in lst:
                lst.remove(q)
            if lst is not None and not lst:
                self._subs.pop(run_id, None)

    def publish(self, event: ProgressEvent, *, close_stream: bool = False) -> None:
        with self._lock:
            targets = list(self._subs.get(event.run_id, ()))
        for q in targets:
            q.put(event)
            if close_stream:
                q.put(None)


class ExecutorEngine:
    """Event-driven runtime host executing frozen ExecutionPlans via an injected SchedulingPolicy."""

    def __init__(
        self,
        config: RuntimeConfig,
        storage: StorageManager,
        registry: CapabilityRegistry,
        planner: Planner,
        dispatcher: ToolDispatcher,
        probe: HardwareProbe,
        *,
        puller: ResourcePuller | None = None,
        policy: SchedulingPolicy | None = None,
        skip_resource_verification: bool = False,
    ) -> None:
        self.config = config
        self.storage = storage
        self.registry = registry
        self.planner = planner
        self.dispatcher = dispatcher
        self.probe = probe
        self.puller = puller or ResourcePuller(config, registry)
        self.policy: SchedulingPolicy = policy or StaticSchedulingPolicy()
        self.skip_resource_verification = skip_resource_verification

        self.queue = WorkflowQueue()
        self.events = EventBus()

        self._lock = threading.RLock()
        self._event_q: queue.Queue[tuple[WakeupEvent, dict[str, Any]]] = queue.Queue()
        self._stop_event = threading.Event()
        self._loop_thread: threading.Thread | None = None

        # Active execution state protected by self._lock
        self._plans: dict[str, ExecutionPlan] = {}
        self._run_timeouts: dict[str, float] = {}
        self._gpu_token_held: bool = False
        self._gpu_token_owner: tuple[str, str] | None = None
        self._active_step: _RuntimeStepState | None = None
        self._in_flight_tool: ToolCall | None = None
        self._in_flight_control_tools: dict[str, ToolCall] = {}
        self._cancelling_steps: dict[tuple[str, str], _RuntimeStepState] = {}
        self._invalidated_call_ids: set[str] = set()
        self._active_temp_dirs: set[Path] = set()
        self._last_activity_mono: float = time.monotonic()
        self._pull_cancel_flags: dict[str, threading.Event] = {}
        # Volatile in-process handoff handles indexed by (run_id, producer_step_id, port).
        self._inproc_handles: dict[tuple[str, str, str], dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Lifecycle & crash recovery
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Recover persisted non-terminal runs, prune stale step/upload temp dirs, and start event loop."""
        with self._lock:
            if self._loop_thread is not None and self._loop_thread.is_alive():
                return
            self._recover_on_startup()
            self._stop_event.clear()
            self._loop_thread = threading.Thread(
                target=self._main_loop,
                name="cast-executor-loop",
                daemon=True,
            )
            self._loop_thread.start()
        self._enqueue_wakeup(WakeupEvent.PERIODIC_CHECK)

    def stop(self, *, terminate_workers: bool = True, timeout_sec: float = 10.0) -> None:
        """Stop the event loop cleanly and optionally terminate managed workers."""
        self._stop_event.set()
        self._enqueue_wakeup(WakeupEvent.PERIODIC_CHECK)
        thread = self._loop_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_sec)
        self._loop_thread = None
        if terminate_workers:
            self.dispatcher.process_manager.terminate_all()

    def _recover_on_startup(self) -> None:
        """Apply crash-recovery rules per queue-and-executor.md and storage-schema.md."""
        active_runs = self.storage.list_runs(statuses=list(NON_TERMINAL_RUN_STATUSES), limit=500)
        now = utc_now_iso()

        for run in active_runs:
            if run.status == RunStatus.PULLING:
                err = ErrorPayload(
                    code=ErrorCode.MISSING_RESOURCE,
                    message="Run interrupted while pulling resources during service restart.",
                    hint="Resubmit the workflow with auto_pull=true or run `cast pull`.",
                    retryable=True,
                )
                for step in run.steps:
                    if step.status in {StepStatus.PENDING, StepStatus.READY}:
                        self.storage.update_step(
                            run.run_id,
                            step.step_id,
                            status=StepStatus.SKIPPED,
                            error=err,
                            finished_at=now,
                        )
                self.storage.update_run(
                    run.run_id,
                    status=RunStatus.FAILED,
                    error=err,
                    finished_at=now,
                )
                continue

            if run.status == RunStatus.UNKNOWN:
                self._plans[run.run_id] = run.plan
                self.queue.register_run(run)
                self.queue.set_device_frozen(True, run.run_id)
                continue

            if run.status in {RunStatus.RUNNING, RunStatus.CANCELLING}:
                had_unknown = False
                unk_err = ErrorPayload(
                    code=ErrorCode.UNKNOWN_STATE,
                    message="Host service restarted while step execution was in-flight; outcome is unknown.",
                    hint=f"Run `cast reconcile {run.run_id} --action probe` or `--action mark-failed`.",
                    retryable=False,
                )
                for step in run.steps:
                    if step.status in {StepStatus.RUNNING, StepStatus.CANCELLING}:
                        had_unknown = True
                        self.storage.update_step(
                            run.run_id,
                            step.step_id,
                            status=StepStatus.UNKNOWN,
                            error=unk_err.model_copy(update={"step_id": step.step_id}),
                        )
                if had_unknown:
                    updated = self.storage.update_run(
                        run.run_id,
                        status=RunStatus.UNKNOWN,
                        error=unk_err,
                    )
                    self._plans[run.run_id] = updated.plan
                    self.queue.register_run(updated)
                    self.queue.set_device_frozen(True, run.run_id)
                    continue

                # No in-flight step survived the crash: settle or re-queue cleanly from persisted step states.
                self._recover_quiescent_run_locked(run, now)
                continue

            if run.status == RunStatus.QUEUED:
                self._plans[run.run_id] = run.plan
                self._run_timeouts[run.run_id] = float(
                    run.workflow.budget.timeout_sec or self.config.default_timeout_sec
                )
                self.queue.register_run(run)

        # Clean stale step/upload temporary directories only; never touch temp_dir/workers.
        for sub_name in ("steps", "uploads"):
            sub_dir = self.config.temp_dir / sub_name
            if sub_dir.is_dir():
                for child in sub_dir.iterdir():
                    try:
                        if child.is_dir():
                            _rmtree_safe(child)
                        else:
                            child.unlink(missing_ok=True)
                    except OSError:
                        pass

    def _recover_quiescent_run_locked(self, run: RunRecord, now: str) -> None:
        """Complete state recovery for a RUNNING/CANCELLING run that has no in-flight steps."""
        if run.status == RunStatus.CANCELLING:
            cancel_err = run.error or ErrorPayload(
                code=ErrorCode.CANCELLED,
                message="Run cancelled before host restart.",
                retryable=True,
            )
            for step in run.steps:
                if step.status in {StepStatus.PENDING, StepStatus.READY}:
                    self.storage.update_step(
                        run.run_id,
                        step.step_id,
                        status=StepStatus.SKIPPED,
                        error=cancel_err.model_copy(update={"step_id": step.step_id}),
                        finished_at=now,
                    )
            self.storage.update_run(
                run.run_id,
                status=RunStatus.CANCELLED,
                error=cancel_err,
                finished_at=now,
            )
            return

        # RUNNING run with no RUNNING/CANCELLING steps:
        failed_step = next((s for s in run.steps if s.status == StepStatus.FAILED), None)
        if failed_step is not None:
            err = failed_step.error or ErrorPayload(
                code=ErrorCode.BACKEND_FAILED,
                step_id=failed_step.step_id,
                message=f"Step {failed_step.step_id!r} failed prior to host restart.",
                retryable=True,
            )
            for step in run.steps:
                if step.status in {StepStatus.PENDING, StepStatus.READY}:
                    self.storage.update_step(
                        run.run_id,
                        step.step_id,
                        status=StepStatus.SKIPPED,
                        error=err.model_copy(update={"step_id": step.step_id}),
                        finished_at=now,
                    )
            self.storage.update_run(
                run.run_id,
                status=RunStatus.FAILED,
                error=err,
                finished_at=now,
            )
            return

        if all(s.status in TERMINAL_STEP_STATUSES for s in run.steps):
            self.storage.update_run(
                run.run_id,
                status=RunStatus.SUCCEEDED,
                finished_at=now,
            )
            return

        # Promote any PENDING steps whose predecessors have all succeeded, then re-queue the run.
        step_by_id = {s.step_id: s for s in run.steps}
        for step in run.steps:
            if step.status != StepStatus.PENDING:
                continue
            if all(step_by_id[dep].status == StepStatus.SUCCEEDED for dep in step.depends_on):
                frozen = run.plan.get_step(step.step_id)
                resolved_inputs: dict[str, str] = {}
                for port, binding in frozen.inputs.items():
                    if isinstance(binding, str):
                        resolved_inputs[port] = binding
                    elif isinstance(binding, dict) and "from" in binding:
                        src_step, src_port = binding["from"].split(".", 1)
                        resolved_inputs[port] = (step_by_id[src_step].outputs or {})[src_port]
                self.storage.update_step(
                    run.run_id,
                    step.step_id,
                    status=StepStatus.READY,
                    inputs=resolved_inputs,
                    queued_at=now,
                )

        requeued = self.storage.update_run(run.run_id, status=RunStatus.QUEUED)
        self._plans[run.run_id] = requeued.plan
        self._run_timeouts[run.run_id] = float(
            requeued.workflow.budget.timeout_sec or self.config.default_timeout_sec
        )
        self.queue.register_run(requeued)

    # ------------------------------------------------------------------
    # Public Service APIs (used by FastAPI routes, CLI, SDK, tests)
    # ------------------------------------------------------------------

    def _refresh_registry_readiness(self) -> None:
        refresher = getattr(self.registry, "refresh_readiness", None)
        if callable(refresher):
            refresher()

    def get_hardware_snapshot(self, device_id: str | None = None) -> HardwareSnapshot:
        return self.probe.sample(device_id=device_id or self.config.device)

    def get_queue_snapshot(self) -> QueueSnapshot:
        alive = self.dispatcher.process_manager.list_alive_workers()
        with self._lock:
            return self.queue.build_snapshot(alive_workers=alive)

    def get_health(self) -> dict[str, Any]:
        hw = self.get_hardware_snapshot()
        with self._lock:
            frozen, frozen_by = self.queue.is_device_frozen()
        return {
            "status": "ok",
            "device": self.config.device,
            "device_frozen": frozen,
            "frozen_by_run_id": frozen_by,
            "hardware": hw.model_dump(mode="json"),
        }

    def build_context_snapshot(self, device_id: str | None = None) -> ReadOnlyContextSnapshot:
        self._refresh_registry_readiness()
        hw = self.get_hardware_snapshot(device_id=device_id)
        with self._lock:
            q_snap = self.queue.build_snapshot(alive_workers=hw.alive_workers)
        history = self.storage.list_execution_records(
            device_name=hw.device_name if hw.device_name and hw.device_name != "unknown" else None,
            limit=50,
        )
        return ReadOnlyContextSnapshot(
            registry_summary=self.registry.build_summary(),
            hardware_snapshot=hw,
            queue_snapshot=q_snap,
            history_records=history,
        )

    def plan_workflow(self, workflow: Workflow, *, device: str | None = None) -> ExecutionPlan:
        ctx = self.build_context_snapshot(device_id=device)
        return self.planner.plan(workflow, context=ctx, target_device=device or self.config.device)

    def upload_artifact(
        self,
        *,
        file_path: Path,
        kind: ArtifactKind | str,
        artifact_type: str | None = None,
        metadata: dict[str, Any] | None = None,
        pinned: bool = False,
        suffix: str | None = None,
    ) -> ArtifactRecord:
        kind_enum = ArtifactKind(kind) if not isinstance(kind, ArtifactKind) else kind
        art_type = artifact_type or kind_enum.value
        type_def = self.registry.get_artifact_type(art_type)
        if artifact_type is not None and type_def is None:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Unknown artifact_type: {artifact_type!r}",
                details={"artifact_type": artifact_type},
            )
        if type_def is not None and type_def.kind != kind_enum:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"artifact_type {art_type!r} belongs to kind {type_def.kind.value!r}, not {kind_enum.value!r}",
            )
        verified_meta = verify_upload(
            file_path,
            kind_enum,
            artifact_type=art_type,
            declared_metadata=metadata,
            artifact_type_def=type_def,
        )
        return self.storage.store_uploaded_artifact(
            src_path=file_path,
            kind=kind_enum,
            artifact_type=art_type,
            metadata=verified_meta,
            pinned=pinned,
            suffix=suffix,
        )

    def submit_run(
        self,
        workflow: Workflow,
        *,
        idempotency_key: str | None = None,
        parent_run_id: str | None = None,
        device: str | None = None,
    ) -> tuple[RunRecord, bool]:
        """Plan, validate, persist, and enqueue (or enter pulling) a Workflow run."""
        request_hash = _compute_idempotent_request_hash(workflow)

        # Ensure runtime workflow has a concrete workflow_id after computing idempotent request_hash.
        if not workflow.workflow_id:
            workflow = workflow.model_copy(update={"workflow_id": new_id("wf")})

        # Check idempotency before device-freeze/planning so replays remain idempotent.
        if idempotency_key is not None:
            with self.storage.db.read_only() as conn:
                row = conn.execute(
                    "SELECT run_id, request_hash FROM runs WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
            if row is not None:
                if row["request_hash"] != request_hash:
                    raise CastError(
                        ErrorCode.IDEMPOTENCY_CONFLICT,
                        "Idempotency-Key already used with a different request payload.",
                        details={"idempotency_key": idempotency_key},
                    )
                return self.storage.require_run(row["run_id"]), False

        with self._lock:
            frozen, frozen_by = self.queue.is_device_frozen()
            if frozen:
                raise CastError(
                    ErrorCode.UNKNOWN_STATE,
                    f"Target device {self.config.device!r} is frozen by unknown run {frozen_by!r}.",
                    hint=f"Reconcile run {frozen_by} via POST /v1/runs/{frozen_by}/reconcile before submitting new runs.",
                    details={"frozen_by_run_id": frozen_by, "device": self.config.device},
                )

        plan = self.plan_workflow(workflow, device=device)

        if plan.missing_resources:
            unpullable = [m for m in plan.missing_resources if not m.pullable]
            if not workflow.auto_pull or unpullable:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    "Required resources are missing and cannot be auto-pulled.",
                    hint="Run `cast pull` or resubmit with auto_pull=true.",
                    details={"missing_resources": [m.model_dump(mode="json") for m in plan.missing_resources]},
                )
            initial_status = RunStatus.PULLING
        else:
            initial_status = RunStatus.QUEUED

        run, created = self.storage.create_run(
            workflow=workflow,
            plan=plan,
            initial_status=initial_status,
            request_hash=request_hash,
            idempotency_key=idempotency_key,
            parent_run_id=parent_run_id,
        )
        if not created:
            return run, False

        with self._lock:
            self._plans[run.run_id] = run.plan
            self._run_timeouts[run.run_id] = float(
                workflow.budget.timeout_sec or self.config.default_timeout_sec
            )
            self.queue.register_run(run)
            self._last_activity_mono = time.monotonic()

        self._emit_run_status(run)

        if initial_status == RunStatus.PULLING:
            self._start_pull_gate(run)
        else:
            self._enqueue_wakeup(WakeupEvent.RUN_QUEUED, {"run_id": run.run_id})

        return run, True

    def get_run(self, run_id: str) -> RunRecord:
        return self.storage.require_run(run_id)

    def cancel_run(self, run_id: str) -> tuple[RunRecord, bool]:
        """Cancel a non-terminal run. Returns (RunRecord, already_cancelled)."""
        with self._lock:
            run = self.storage.require_run(run_id)
            if run.status == RunStatus.CANCELLED:
                return run, True
            if run.status in {RunStatus.SUCCEEDED, RunStatus.FAILED}:
                raise CastError(
                    ErrorCode.INVALID_STATE,
                    f"Cannot cancel run {run_id!r} in terminal state {run.status.value!r}.",
                    details={"run_id": run_id, "status": run.status.value},
                )
            if run.status == RunStatus.UNKNOWN:
                raise CastError(
                    ErrorCode.INVALID_STATE,
                    f"Run {run_id!r} is in 'unknown' state and must be resolved via reconcile.",
                    details={"run_id": run_id, "status": run.status.value},
                )

            now = utc_now_iso()
            cancel_err = ErrorPayload(
                code=ErrorCode.CANCELLED,
                message="Run cancelled by user request.",
                retryable=True,
            )

            if run_id in self._pull_cancel_flags:
                self._pull_cancel_flags[run_id].set()

            for step_id in self.queue.get_unstarted_steps(run_id):
                self.storage.update_step(
                    run_id,
                    step_id,
                    status=StepStatus.SKIPPED,
                    error=cancel_err.model_copy(update={"step_id": step_id}),
                    finished_at=now,
                )
                self.queue.mark_step_status(run_id, step_id, StepStatus.SKIPPED)
                self._emit_step_status(run_id, step_id, StepStatus.SKIPPED)

            in_flight_ids = self.queue.get_in_flight_steps(run_id)
            if not in_flight_ids:
                self._cleanup_run_inproc_handles_locked(run_id)
                updated = self.storage.update_run(
                    run_id,
                    status=RunStatus.CANCELLED,
                    error=cancel_err,
                    finished_at=now,
                )
                self.queue.mark_run_status(run_id, RunStatus.CANCELLED)
                self._plans.pop(run_id, None)
                self._run_timeouts.pop(run_id, None)
                self._emit_run_status(updated, close_stream=True)
                return updated, False

            for step_id in in_flight_ids:
                self.storage.update_step(
                    run_id,
                    step_id,
                    status=StepStatus.CANCELLING,
                    error=cancel_err.model_copy(update={"step_id": step_id}),
                )
                self.queue.mark_step_status(run_id, step_id, StepStatus.CANCELLING)
                self._emit_step_status(run_id, step_id, StepStatus.CANCELLING)

                if (
                    self._active_step is not None
                    and self._active_step.progress.run_id == run_id
                    and self._active_step.progress.step_id == step_id
                ):
                    st = self._active_step
                    if st.in_flight_call is not None:
                        self._invalidated_call_ids.add(st.in_flight_call.call_id)
                    self._cancelling_steps[(run_id, step_id)] = st

            updated = self.storage.update_run(run_id, status=RunStatus.CANCELLING, error=cancel_err)
            self.queue.mark_run_status(run_id, RunStatus.CANCELLING)
            self._emit_run_status(updated)

        self._enqueue_wakeup(WakeupEvent.CANCEL_REQUESTED, {"run_id": run_id})
        return updated, False

    def retry_step(
        self,
        run_id: str,
        step_id: str,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> RunRecord:
        """Create an independent single-step Workflow run retrying a failed/cancelled step."""
        orig_run = self.storage.require_run(run_id)
        if orig_run.status not in {RunStatus.FAILED, RunStatus.CANCELLED}:
            raise CastError(
                ErrorCode.INVALID_STATE,
                f"Single-step retry requires original run to be failed or cancelled, got {orig_run.status.value!r}.",
                step_id=step_id,
            )

        orig_step = self.storage.get_step(run_id, step_id)
        if orig_step is None:
            raise CastError(
                ErrorCode.NOT_FOUND,
                f"Step {step_id!r} not found in run {run_id!r}.",
                step_id=step_id,
            )
        if orig_step.status not in {StepStatus.FAILED, StepStatus.CANCELLED}:
            raise CastError(
                ErrorCode.INVALID_STATE,
                f"Step {step_id!r} must be failed or cancelled to retry, got {orig_step.status.value!r}.",
                step_id=step_id,
            )
        if orig_step.inputs is None:
            raise CastError(
                ErrorCode.INVALID_STATE,
                f"Step {step_id!r} inputs were never resolved (e.g. pulling failure); resubmit the workflow instead.",
                step_id=step_id,
            )

        verified_inputs: dict[str, str] = {}
        for port, artifact_id in orig_step.inputs.items():
            if isinstance(artifact_id, str) and artifact_id.startswith("inproc:"):
                raise CastError(
                    ErrorCode.INVALID_STATE,
                    f"Step {step_id!r} input port {port!r} depends on a volatile in-process handle ({artifact_id}) "
                    "and cannot be retried independently.",
                    step_id=step_id,
                    hint="Resubmit the full workflow or its colocate: in_process group instead.",
                    details={"port": port, "handle_ref": artifact_id},
                )
            ok, _art, reason = self.storage.verify_artifact_integrity(artifact_id)
            if not ok:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"Upstream input artifact {artifact_id!r} for port {port!r} is no longer valid: {reason}",
                    step_id=step_id,
                    hint="The upstream artifact may have been reclaimed by GC; rerun the full workflow.",
                    details={"port": port, "artifact_id": artifact_id},
                )
            verified_inputs[port] = artifact_id

        ov = dict(overrides or {})
        param_overrides: dict[str, Any] = {}
        option_overrides: dict[str, Any] = {}
        quality_overrides: dict[str, Any] = {}
        budget_overrides: dict[str, Any] = {}

        if ov:
            unknown_top = set(ov.keys()) - _ALLOWED_RETRY_OVERRIDE_KEYS
            if unknown_top:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Retry overrides only allow {sorted(_ALLOWED_RETRY_OVERRIDE_KEYS)}; got {sorted(unknown_top)}.",
                    step_id=step_id,
                    details={"disallowed_keys": sorted(unknown_top)},
                )
            if "params" in ov:
                if not isinstance(ov["params"], dict):
                    raise CastError(ErrorCode.INVALID_INPUT, "overrides.params must be a dict", step_id=step_id)
                param_overrides = dict(ov["params"])
            if "options" in ov:
                if not isinstance(ov["options"], dict):
                    raise CastError(ErrorCode.INVALID_INPUT, "overrides.options must be a dict", step_id=step_id)
                option_overrides = dict(ov["options"])
            if "quality" in ov:
                if not isinstance(ov["quality"], dict):
                    raise CastError(ErrorCode.INVALID_INPUT, "overrides.quality must be a dict", step_id=step_id)
                quality_overrides = dict(ov["quality"])
            if "budget" in ov:
                if not isinstance(ov["budget"], dict):
                    raise CastError(ErrorCode.INVALID_INPUT, "overrides.budget must be a dict", step_id=step_id)
                budget_overrides = dict(ov["budget"])

        orig_spec = next((s for s in orig_run.workflow.steps if s.step_id == step_id), None)
        orig_frozen = orig_run.plan.get_step(step_id)

        non_request_keys = set(orig_frozen.launch_args.keys()) | set(orig_frozen.init_options.keys())
        base_params = {
            k: v for k, v in orig_frozen.effective_params.items() if k not in non_request_keys
        }
        if orig_frozen.seed is not None:
            base_params.setdefault("seed", orig_frozen.seed)
        merged_params = {**base_params, **param_overrides}

        base_options = {**orig_frozen.launch_args, **orig_frozen.init_options}
        merged_options = {**base_options, **option_overrides}

        reuse_cache = orig_spec.reuse_cache if orig_spec is not None else orig_frozen.reuse_cache
        acceptance = (
            list(orig_spec.acceptance)
            if orig_spec is not None
            else list((orig_frozen.acceptance_spec or {}).get("rules") or [])
        )
        profile = orig_spec.profile if orig_spec is not None else None

        if orig_frozen.task == "comfyui-workflow@1":
            tpl = orig_frozen.bound_resources.get("template") or {}
            wf_params = dict(merged_params)
            if "workflow_api_json" not in wf_params and isinstance(orig_frozen.bound_resources.get("template_json"), dict):
                wf_params["workflow_api_json"] = orig_frozen.bound_resources["template_json"]
            if "node_overrides" not in wf_params and isinstance(tpl.get("node_overrides"), dict):
                wf_params["node_overrides"] = tpl["node_overrides"]
            if "input_node_mapping" not in wf_params and isinstance(tpl.get("input_node_mapping"), dict):
                wf_params["input_node_mapping"] = tpl["input_node_mapping"]
            if "output_node_mapping" not in wf_params and isinstance(tpl.get("output_node_mapping"), dict):
                wf_params["output_node_mapping"] = tpl["output_node_mapping"]
            retry_spec = StepSpec(
                step_id=orig_frozen.step_id,
                kind=StepKind.TASK,
                task="comfyui-workflow@1",
                backend=orig_frozen.backend_id,
                profile=profile,
                inputs=verified_inputs,
                params=wf_params,
                options=merged_options,
                reuse_cache=reuse_cache,
                acceptance=acceptance,
            )
        else:
            retry_spec = StepSpec(
                step_id=orig_frozen.step_id,
                kind=StepKind.MODEL,
                model=orig_frozen.model_id,
                operation=orig_frozen.operation,
                unit_id=orig_frozen.unit_id,
                weight_variant=orig_frozen.weight_variant,
                implementation_id=orig_frozen.implementation_id,
                backend=orig_frozen.backend_id,
                profile=profile,
                inputs=verified_inputs,
                params=merged_params,
                options=merged_options,
                reuse_cache=reuse_cache,
                acceptance=acceptance,
            )

        new_quality = orig_run.workflow.quality.model_copy(update=quality_overrides)
        new_budget = orig_run.workflow.budget.model_copy(update=budget_overrides)
        retry_workflow = Workflow(
            steps=[retry_spec],
            auto_pull=orig_run.workflow.auto_pull,
            quality=new_quality,
            budget=new_budget,
        )

        new_run, _ = self.submit_run(retry_workflow, parent_run_id=run_id)
        return new_run

    def reconcile_run(self, run_id: str, action: str) -> dict[str, Any]:
        """Explicitly reconcile an `unknown` run via `probe` or `mark_failed` to unfreeze device."""
        norm_action = action.strip().lower().replace("-", "_")
        if norm_action not in {"probe", "mark_failed"}:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Unsupported reconcile action {action!r}; expected 'probe' or 'mark_failed'.",
            )

        with self._lock:
            run = self.storage.require_run(run_id)
            if run.status != RunStatus.UNKNOWN:
                raise CastError(
                    ErrorCode.INVALID_STATE,
                    f"Run {run_id!r} is in state {run.status.value!r}; reconcile applies only to 'unknown' runs.",
                    details={"run_id": run_id, "status": run.status.value},
                )

            unknown_steps = [s for s in run.steps if s.status == StepStatus.UNKNOWN]
            if norm_action == "mark_failed":
                return self._reconcile_mark_failed_locked(run, unknown_steps)
            return self._reconcile_probe_locked(run, unknown_steps)

    def mark_run_unknown(self, run_id: str, step_id: str, reason: str = "") -> RunRecord:
        """Transition a step and its run into `unknown` and freeze the target device."""
        with self._lock:
            err = ErrorPayload(
                code=ErrorCode.UNKNOWN_STATE,
                step_id=step_id,
                message=reason or f"Step {step_id!r} entered unknown state; explicit reconcile required.",
                hint=f"Call reconcile(run_id={run_id!r}, action='probe' | 'mark_failed').",
                retryable=False,
            )
            return self._freeze_step_unknown_locked(run_id, step_id, err)

    def run_gc(
        self,
        *,
        max_age_days: float | None = None,
        max_size_bytes: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Run artifact GC under consistent lock order (_lock -> storage.publish_lock)."""
        eff_max_age = (
            self.config.gc_default_max_age_days
            if (max_age_days is None and max_size_bytes is None)
            else max_age_days
        )
        with self._lock:
            active_temps = set(self._active_temp_dirs)
            return self.storage.run_gc(
                max_age_days=eff_max_age,
                max_size_bytes=max_size_bytes,
                dry_run=dry_run,
                active_temp_dirs=active_temps,
            )

    def subscribe_events(self, run_id: str) -> queue.Queue[ProgressEvent | None]:
        return self.events.subscribe(run_id)

    def unsubscribe_events(self, run_id: str, sub: queue.Queue[ProgressEvent | None]) -> None:
        self.events.unsubscribe(run_id, sub)

    # ------------------------------------------------------------------
    # Pre-queue async `pulling` gate (never holds GPU token)
    # ------------------------------------------------------------------

    def _start_pull_gate(self, run: RunRecord) -> None:
        cancel_flag = threading.Event()
        with self._lock:
            self._pull_cancel_flags[run.run_id] = cancel_flag

        def _worker() -> None:
            try:
                def _on_pull_progress(msg: str, cur: int | None, total: int | None) -> None:
                    self.events.publish(
                        ProgressEvent(
                            run_id=run.run_id,
                            event_type="pulling",
                            current=cur,
                            total=total,
                            message=msg,
                        )
                    )

                pull_kwargs: dict[str, Any] = {"progress_cb": _on_pull_progress}
                try:
                    sig = inspect.signature(self.puller.pull_resources)
                    if "cancel_check" in sig.parameters:
                        pull_kwargs["cancel_check"] = cancel_flag.is_set
                except (TypeError, ValueError):
                    pass

                self.puller.pull_resources(list(run.plan.missing_resources), **pull_kwargs)
                self._refresh_registry_readiness()
                self._finish_pull_success(run.run_id, cancel_flag)
            except Exception as exc:
                self._finish_pull_failure(run.run_id, exc, cancel_flag)
            finally:
                with self._lock:
                    self._pull_cancel_flags.pop(run.run_id, None)

        threading.Thread(
            target=_worker,
            name=f"cast-pull-{run.run_id}",
            daemon=True,
        ).start()

    def _finish_pull_success(self, run_id: str, cancel_flag: threading.Event) -> None:
        with self._lock:
            run = self.storage.get_run(run_id)
            if run is None or run.status in TERMINAL_RUN_STATUSES or cancel_flag.is_set():
                return
            if run.status == RunStatus.CANCELLING:
                now = utc_now_iso()
                err = ErrorPayload(code=ErrorCode.CANCELLED, message="Cancelled during pulling.", retryable=True)
                for sid in self.queue.get_unstarted_steps(run_id):
                    self.storage.update_step(run_id, sid, status=StepStatus.SKIPPED, error=err, finished_at=now)
                    self.queue.mark_step_status(run_id, sid, StepStatus.SKIPPED)
                updated = self.storage.update_run(run_id, status=RunStatus.CANCELLED, error=err, finished_at=now)
                self.queue.mark_run_status(run_id, RunStatus.CANCELLED)
                self._plans.pop(run_id, None)
                self._run_timeouts.pop(run_id, None)
                self._emit_run_status(updated, close_stream=True)
                return

            now = utc_now_iso()
            plan = run.plan
            for root_id in self.queue.get_root_steps(run_id):
                frozen = plan.get_step(root_id)
                direct_inputs = {p: v for p, v in frozen.inputs.items() if isinstance(v, str)}
                self.storage.update_step(
                    run_id,
                    root_id,
                    status=StepStatus.READY,
                    inputs=direct_inputs,
                    queued_at=now,
                )
                self.queue.mark_step_status(
                    run_id,
                    root_id,
                    StepStatus.READY,
                    queued_at=now,
                    inputs=direct_inputs,
                )
                self._emit_step_status(run_id, root_id, StepStatus.READY)

            updated = self.storage.update_run(run_id, status=RunStatus.QUEUED)
            self.queue.mark_run_status(run_id, RunStatus.QUEUED)
            self._last_activity_mono = time.monotonic()
            self._emit_run_status(updated)

        self._enqueue_wakeup(WakeupEvent.RUN_QUEUED, {"run_id": run_id})

    def _finish_pull_failure(self, run_id: str, exc: Exception, cancel_flag: threading.Event) -> None:
        with self._lock:
            run = self.storage.get_run(run_id)
            if run is None or run.status in TERMINAL_RUN_STATUSES:
                return
            now = utc_now_iso()
            if (
                cancel_flag.is_set()
                or run.status == RunStatus.CANCELLING
                or (isinstance(exc, CastError) and exc.code == ErrorCode.CANCELLED)
            ):
                err = ErrorPayload(code=ErrorCode.CANCELLED, message="Cancelled during pulling.", retryable=True)
                final_status = RunStatus.CANCELLED
            elif isinstance(exc, CastError):
                err = exc.to_payload()
                final_status = RunStatus.FAILED
            else:
                err = ErrorPayload(
                    code=ErrorCode.MISSING_RESOURCE,
                    message=f"Resource preparation failed during pulling: {exc}",
                    retryable=True,
                )
                final_status = RunStatus.FAILED

            for sid in self.queue.get_unstarted_steps(run_id):
                self.storage.update_step(
                    run_id,
                    sid,
                    status=StepStatus.SKIPPED,
                    error=err.model_copy(update={"step_id": sid}),
                    finished_at=now,
                )
                self.queue.mark_step_status(run_id, sid, StepStatus.SKIPPED)
                self._emit_step_status(run_id, sid, StepStatus.SKIPPED)

            updated = self.storage.update_run(run_id, status=final_status, error=err, finished_at=now)
            self.queue.mark_run_status(run_id, final_status)
            self._plans.pop(run_id, None)
            self._run_timeouts.pop(run_id, None)
            self._emit_run_status(updated, close_stream=True)

    # ------------------------------------------------------------------
    # Event & tool-feedback main loop
    # ------------------------------------------------------------------

    def _enqueue_wakeup(self, event: WakeupEvent, payload: dict[str, Any] | None = None) -> None:
        self._event_q.put((event, payload or {}))

    def _main_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                event, payload = self._event_q.get(timeout=max(0.1, float(self.config.poll_interval_sec)))
            except queue.Empty:
                event, payload = WakeupEvent.PERIODIC_CHECK, {}

            if self._stop_event.is_set():
                break

            try:
                self._handle_wakeup(event, payload)
            except Exception as exc:
                logger.exception("Unhandled error in executor main loop on event %s", event.value)
                self._handle_loop_exception(exc)

    def _handle_loop_exception(self, exc: Exception) -> None:
        """Fail active step cleanly on unexpected loop errors instead of silently spinning."""
        with self._lock:
            st = self._active_step
            if st is None:
                return
            err = ErrorPayload(
                code=ErrorCode.BACKEND_FAILED,
                step_id=st.progress.step_id,
                message=f"Executor host loop error: {exc}",
                retryable=True,
                details={"exception_type": type(exc).__name__},
            )
            if self._in_flight_tool is not None or st.must_freeze_unknown or st.uncertain_worker_id:
                self._freeze_step_unknown_locked(st.progress.run_id, st.progress.step_id, err)
            else:
                self._fail_step_locked(st.progress.run_id, st.progress.step_id, err, runtime_state=st)

    def _handle_wakeup(self, event: WakeupEvent, payload: dict[str, Any]) -> None:
        last_result: ToolResult | None = payload.get("tool_result")
        orig_call: ToolCall | None = payload.get("tool_call")
        is_control: bool = bool(payload.get("is_control", False))

        with self._lock:
            if event in {WakeupEvent.TOOL_SUCCEEDED, WakeupEvent.TOOL_FAILED} and last_result is not None:
                self._record_tool_completion_locked(last_result, orig_call=orig_call, is_control=is_control)

            for step_iter in range(32):
                cur_event = event if step_iter == 0 else WakeupEvent.PERIODIC_CHECK
                cur_last = last_result if step_iter == 0 else None

                self._settle_cancelling_steps_locked()

                # Enforce step-level timeout deadline if no GPU tool is currently in flight.
                if (
                    self._active_step is not None
                    and self._in_flight_tool is None
                    and time.monotonic() >= self._active_step.deadline_mono
                ):
                    st = self._active_step
                    timeout_err = ErrorPayload(
                        code=ErrorCode.BACKEND_FAILED,
                        step_id=st.progress.step_id,
                        message="Step exceeded configured timeout budget.",
                        retryable=True,
                    )
                    if st.must_freeze_unknown or st.uncertain_worker_id:
                        self._freeze_step_unknown_locked(st.progress.run_id, st.progress.step_id, timeout_err)
                    else:
                        self._fail_step_locked(st.progress.run_id, st.progress.step_id, timeout_err, runtime_state=st)
                    continue

                ctx = self._build_scheduling_context_locked(cur_event, cur_last)
                decision = self.policy.decide(ctx)

                progressed = self._apply_decision_locked(decision)
                if not progressed:
                    break

    def _record_tool_completion_locked(
        self,
        result: ToolResult,
        *,
        orig_call: ToolCall | None = None,
        is_control: bool,
    ) -> None:
        tool_event = StepToolEvent(
            call_id=result.call_id,
            tool=result.tool,
            worker_id=result.worker_id,
            args=dict(orig_call.args) if orig_call is not None else {},
            status=result.status,
            result=dict(result.result) if isinstance(result.result, dict) else None,
            error=result.error,
            duration_ms=result.duration_ms,
            is_control=is_control,
        )

        if is_control:
            self._in_flight_control_tools.pop(result.call_id, None)
            for st in list(self._cancelling_steps.values()):
                matches_step = (
                    (orig_call is not None and orig_call.run_id == st.progress.run_id and orig_call.step_id == st.progress.step_id)
                    or (result.worker_id is not None and st.progress.worker_id == result.worker_id)
                )
                if matches_step:
                    st.progress.control_history.append(tool_event)
                    if (
                        result.tool == "worker_terminate"
                        and result.status == ToolStatus.OK
                        and bool((result.result or {}).get("terminated"))
                    ):
                        st.cancel_stop_confirmed = True
                        st.progress.worker_id = None
                    elif (
                        result.status == ToolStatus.OK
                        and isinstance(result.result, dict)
                        and result.result.get("stopped") is True
                    ):
                        st.cancel_stop_confirmed = True
            return

        # Non-control tool finished
        if self._in_flight_tool is not None and self._in_flight_tool.call_id == result.call_id:
            self._in_flight_tool = None

        self._last_activity_mono = time.monotonic()

        if self._active_step is not None:
            self._sample_step_peaks_locked(self._active_step)

        if result.call_id in self._invalidated_call_ids:
            self._invalidated_call_ids.discard(result.call_id)
            if self._active_step is not None and self._active_step.in_flight_call is not None:
                if self._active_step.in_flight_call.call_id == result.call_id:
                    self._active_step.in_flight_call = None
                    self._active_step.progress.active_call_id = None
            return

        st = self._active_step
        if st is None:
            return

        if st.in_flight_call is not None and st.in_flight_call.call_id == result.call_id:
            st.in_flight_call = None
            st.progress.active_call_id = None

        st.progress.tool_history.append(tool_event)

        # Track uncertain execution safety invariants in engine hard layer
        if result.status == ToolStatus.ERROR:
            if result.error and bool((result.error.details or {}).get("execution_uncertain")):
                st.uncertain_error = result.error
                if st.progress.external_job_id or (orig_call and "prompt_id" in orig_call.args):
                    st.must_freeze_unknown = True
                else:
                    st.uncertain_worker_id = result.worker_id or st.progress.worker_id
            elif result.tool == "worker_terminate" and st.uncertain_worker_id and result.worker_id == st.uncertain_worker_id:
                st.must_freeze_unknown = True
            return

        # ToolStatus.OK: record generic runtime observations without backend-specific branching
        res = result.result if isinstance(result.result, dict) else {}

        if result.tool == "worker_start" and res.get("worker_id"):
            st.progress.worker_id = str(res["worker_id"])
            st.progress.cold_load_ms += result.duration_ms
        elif result.tool == "worker_terminate":
            if st.uncertain_worker_id and result.worker_id == st.uncertain_worker_id:
                if bool(res.get("terminated")):
                    st.uncertain_worker_id = None
                else:
                    st.must_freeze_unknown = True
            if st.progress.worker_id == result.worker_id and bool(res.get("terminated")):
                st.progress.worker_id = None

        if isinstance(res.get("load_ms"), (int, float)):
            st.progress.cold_load_ms += int(res["load_ms"])
        if isinstance(res.get("infer_ms"), (int, float)):
            st.progress.infer_ms += int(res["infer_ms"])
        elif isinstance(res.get("node_timings"), dict) and res["node_timings"]:
            st.progress.infer_ms += sum(
                int(v) for v in res["node_timings"].values() if isinstance(v, (int, float))
            )

        # [P0-3] Sync authoritative external_job_id / prompt_id returned by external engines
        auth_job_id = res.get("external_job_id") or res.get("prompt_id")
        if isinstance(auth_job_id, str) and auth_job_id:
            if st.progress.external_job_id != auth_job_id:
                st.progress.external_job_id = auth_job_id
                self.storage.update_step(
                    st.progress.run_id,
                    st.progress.step_id,
                    external_job_id=auth_job_id,
                )
                self.queue.mark_step_status(
                    st.progress.run_id,
                    st.progress.step_id,
                    StepStatus.RUNNING,
                    external_job_id=auth_job_id,
                )

        # [P0-4] External status `not_found` is uncertain -> must freeze unknown until reconciled
        if str(res.get("external_status") or "").lower() == "not_found":
            st.must_freeze_unknown = True

    def _settle_cancelling_steps_locked(self) -> None:
        """Finalize cancelling steps once in-flight GPU work has stopped; never publish outputs."""
        for key, st in list(self._cancelling_steps.items()):
            run_id, step_id = key
            if st.in_flight_call is not None and not st.cancel_stop_confirmed:
                continue
            ctrl_running = any(
                c.run_id == run_id and c.step_id == step_id
                for c in self._in_flight_control_tools.values()
            )
            if ctrl_running:
                continue

            now = utc_now_iso()
            cancel_err = ErrorPayload(
                code=ErrorCode.CANCELLED,
                step_id=step_id,
                message="Step cancelled by user request.",
                retryable=True,
            )
            self.storage.update_step(
                run_id,
                step_id,
                status=StepStatus.CANCELLED,
                error=cancel_err,
                finished_at=now,
            )
            self.queue.mark_step_status(run_id, step_id, StepStatus.CANCELLED)
            self._emit_step_status(run_id, step_id, StepStatus.CANCELLED)

            self.storage.insert_execution_record(
                ExecutionRecord(
                    run_id=run_id,
                    step_id=step_id,
                    device_name=st.device_name,
                    backend_id=st.progress.frozen_step.backend_id,
                    model_id=st.progress.frozen_step.model_id,
                    package_version=st.progress.frozen_step.package_version,
                    implementation_id=st.progress.frozen_step.implementation_id,
                    weight_revision=st.progress.frozen_step.weight_revision,
                    env_lock_hash=st.progress.frozen_step.env_lock_hash,
                    instance_fingerprint=st.progress.frozen_step.instance_fingerprint,
                    effective_params=st.progress.frozen_step.effective_params,
                    status="cancelled",
                    cache_hit=False,
                    cold_load_ms=st.progress.cold_load_ms,
                    infer_ms=st.progress.infer_ms,
                    peak_vram_mib=st.peak_vram_mib,
                    peak_host_ram_mib=st.peak_host_ram_mib,
                    error_code=ErrorCode.CANCELLED.value,
                    error_message=cancel_err.message,
                    created_at=now,
                )
            )

            self._cleanup_step_temp_locked(st.temp_dir)
            self._cancelling_steps.pop(key, None)
            self._release_gpu_token_if_owner(run_id, step_id)

            if not self.queue.get_in_flight_steps(run_id):
                self._cleanup_run_inproc_handles_locked(run_id)
                updated = self.storage.update_run(
                    run_id,
                    status=RunStatus.CANCELLED,
                    error=cancel_err.model_copy(update={"step_id": None}),
                    finished_at=now,
                )
                self.queue.mark_run_status(run_id, RunStatus.CANCELLED)
                self._plans.pop(run_id, None)
                self._run_timeouts.pop(run_id, None)
                self._emit_run_status(updated, close_stream=True)

    @staticmethod
    def _step_supports_cache(frozen: FrozenStep) -> bool:
        """Only steps whose inputs AND outputs are all disk `artifact` boundaries participate in step_cache."""
        if any(mode != "artifact" for mode in frozen.input_delivery.values()):
            return False
        if any(mode != "artifact" for mode in frozen.output_delivery.values()):
            return False
        return True

    @classmethod
    def _step_allows_cache_lookup(cls, frozen: FrozenStep) -> bool:
        return bool(frozen.reuse_cache) and cls._step_supports_cache(frozen)

    def _protected_worker_ids_locked(self) -> list[str]:
        wids: list[str] = []
        seen: set[str] = set()
        for entry in self._inproc_handles.values():
            if entry.get("remaining_consumers"):
                wid = str(entry.get("worker_id") or "")
                if wid and wid not in seen:
                    seen.add(wid)
                    wids.append(wid)
        return wids

    def _inproc_priority_step_keys_locked(
        self,
        ready_views: list[Any],
        ready_frozen: dict[str, FrozenStep],
    ) -> list[str]:
        prio: list[str] = []
        for rv in ready_views:
            key = f"{rv.run_id}:{rv.step_id}"
            frozen = ready_frozen.get(key)
            if frozen is None:
                continue
            if any(mode == "in_process" for mode in frozen.input_delivery.values()):
                prio.append(key)
        return prio

    def _drop_inproc_handles_locked(self, worker_id: str, handle_ids: list[str]) -> None:
        if not worker_id or not handle_ids:
            return
        alive = {w.worker_id: w for w in self.dispatcher.process_manager.list_alive_workers()}
        worker = alive.get(worker_id)
        if worker is None or worker.backend_id != "diffusers":
            return
        try:
            self.dispatcher.dispatch(
                ToolCall(
                    tool="diffusers_drop_handles",
                    worker_id=worker_id,
                    args={"handle_ids": list(handle_ids)},
                    timeout_sec=15.0,
                )
            )
        except Exception as exc:
            logger.debug("Ignoring diffusers_drop_handles failure on %s: %s", worker_id, exc)

    def _cleanup_run_inproc_handles_locked(self, run_id: str) -> None:
        by_worker: dict[str, list[str]] = {}
        to_remove = [k for k in self._inproc_handles if k[0] == run_id]
        for k in to_remove:
            entry = self._inproc_handles.pop(k, None)
            if entry and entry.get("worker_id") and entry.get("handle_id"):
                by_worker.setdefault(str(entry["worker_id"]), []).append(str(entry["handle_id"]))
        for wid, hids in by_worker.items():
            self._drop_inproc_handles_locked(wid, hids)

    @staticmethod
    def _verify_inproc_handle_entry(
        frozen: FrozenStep,
        port_name: str,
        entry: dict[str, Any],
    ) -> None:
        hid = entry.get("handle_id")
        if not isinstance(hid, str) or not hid:
            raise CastError(
                ErrorCode.INVALID_OUTPUT,
                f"In-process output port {port_name!r} missing valid 'handle_id'.",
                step_id=frozen.step_id,
            )
        meta = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        port_spec = frozen.output_specs.get(port_name) or {}
        if str(entry.get("kind") or port_spec.get("artifact_type") or "image") == "image":
            w = meta.get("width")
            h = meta.get("height")
            if not (isinstance(w, int) and w > 0 and isinstance(h, int) and h > 0):
                raise CastError(
                    ErrorCode.INVALID_OUTPUT,
                    f"In-process image handle on port {port_name!r} reported invalid dimensions: {meta!r}",
                    step_id=frozen.step_id,
                )
            exp_w = port_spec.get("expected_width") or frozen.effective_params.get("width")
            exp_h = port_spec.get("expected_height") or frozen.effective_params.get("height")
            if (
                isinstance(exp_w, int)
                and exp_w > 0
                and isinstance(exp_h, int)
                and exp_h > 0
                and not frozen.inputs
                and (w != exp_w or h != exp_h)
            ):
                raise CastError(
                    ErrorCode.INVALID_OUTPUT,
                    f"In-process image handle on port {port_name!r} dimensions {w}x{h} do not match expected {exp_w}x{exp_h}.",
                    step_id=frozen.step_id,
                )

    def _detect_ready_cache_hits_locked(
        self,
        ready_views: list[Any],
        ready_frozen: dict[str, FrozenStep],
        device_name: str,
    ) -> list[str]:
        """Lightweight read-only check so cache-hit ready steps are never blocked by VRAM pre-check."""
        hits: list[str] = []
        for rv in ready_views:
            key = f"{rv.run_id}:{rv.step_id}"
            frozen = ready_frozen.get(key)
            if frozen is None or not self._step_allows_cache_lookup(frozen):
                continue
            step_rec = self.queue.get_step(rv.run_id, rv.step_id)
            if step_rec is None:
                continue
            in_arts: dict[str, ArtifactRecord] = {}
            missing_in = False
            for port, aid in (step_rec.inputs or {}).items():
                art = self.storage.get_artifact(aid)
                if art is None:
                    missing_in = True
                    break
                in_arts[port] = art
            if missing_in:
                continue
            ck = compute_step_cache_key(
                input_artifacts=in_arts,
                model_id=frozen.model_id,
                implementation_id=frozen.implementation_id,
                package_version=frozen.package_version,
                weight_revision=frozen.weight_revision,
                env_lock_hash=frozen.env_lock_hash,
                config_or_template_hash=frozen.config_or_template_hash,
                effective_params=frozen.effective_params,
                device_name=device_name,
            )
            if self.storage.get_step_cache(ck) is not None:
                hits.append(key)
        return hits

    def _build_scheduling_context_locked(
        self,
        event: WakeupEvent,
        last_tool_result: ToolResult | None,
    ) -> SchedulingContext:
        hw = self.probe.sample(device_id=self.config.device)
        q_snap = self.queue.build_snapshot(alive_workers=hw.alive_workers)
        snapshot = ReadOnlyContextSnapshot(
            registry_summary=self.registry.build_summary(),
            hardware_snapshot=hw,
            queue_snapshot=q_snap,
            history_records=[],
        )

        ready_frozen: dict[str, FrozenStep] = {}
        for rv in q_snap.ready_steps:
            plan = self._plans.get(rv.run_id)
            if plan is None:
                run = self.storage.get_run(rv.run_id)
                if run is not None:
                    plan = run.plan
                    self._plans[rv.run_id] = plan
            if plan is not None:
                ready_frozen[f"{rv.run_id}:{rv.step_id}"] = plan.get_step(rv.step_id).model_copy(deep=True)

        device_name = hw.device_name or "unknown"
        cache_hit_keys = (
            self._detect_ready_cache_hits_locked(q_snap.ready_steps, ready_frozen, device_name)
            if not self._gpu_token_held and q_snap.ready_steps
            else []
        )
        inproc_prio_keys = (
            self._inproc_priority_step_keys_locked(q_snap.ready_steps, ready_frozen)
            if not self._gpu_token_held and q_snap.ready_steps
            else []
        )
        protected_wids = self._protected_worker_ids_locked()

        active_prog: ActiveStepProgress | None = None
        if (
            self._active_step is not None
            and (self._active_step.progress.run_id, self._active_step.progress.step_id)
            not in self._cancelling_steps
        ):
            remaining = max(0.0, self._active_step.deadline_mono - time.monotonic())
            self._active_step.progress.remaining_timeout_sec = remaining
            active_prog = self._active_step.progress.model_copy(deep=True)

        cancelling_progs = [
            st.progress.model_copy(deep=True) for st in self._cancelling_steps.values()
        ]
        idle_sec = max(0.0, time.monotonic() - self._last_activity_mono)

        list_tools_fn = getattr(self.dispatcher, "list_declared_tools", None)
        declared_tools = list_tools_fn() if callable(list_tools_fn) else []
        step_history = list(active_prog.tool_history) if active_prog is not None else []

        return SchedulingContext(
            event=event,
            snapshot=snapshot,
            target_device=self.config.device,
            gpu_token_held=self._gpu_token_held,
            gpu_token_owner=self._gpu_token_owner,
            active_step=active_prog,
            in_flight_tool=self._in_flight_tool.model_copy(deep=True) if self._in_flight_tool else None,
            in_flight_control_tools=[
                c.model_copy(deep=True) for c in self._in_flight_control_tools.values()
            ],
            cancelling_steps=cancelling_progs,
            ready_frozen_steps=ready_frozen,
            cache_hit_step_keys=cache_hit_keys,
            inproc_priority_step_keys=inproc_prio_keys,
            protected_worker_ids=protected_wids,
            declared_tools=declared_tools,
            history=step_history,
            last_tool_result=last_tool_result,
            idle_sec=idle_sec,
            idle_timeout_sec=self.config.idle_timeout_sec,
        )

    # ------------------------------------------------------------------
    # Applying SchedulingDecision (hard gates only; zero policy heuristics)
    # ------------------------------------------------------------------

    def _apply_decision_locked(self, decision: SchedulingDecision) -> bool:
        if decision.kind == DecisionKind.NOOP:
            return False

        if decision.kind == DecisionKind.SELECT_STEP:
            if not decision.selected_run_id or not decision.selected_step_id:
                return False
            return self._select_step_locked(decision.selected_run_id, decision.selected_step_id)

        if decision.kind == DecisionKind.TOOL_CALL:
            if decision.tool_call is None:
                return False
            self._dispatch_tool_call_locked(decision)
            return False

        if decision.kind == DecisionKind.COMPLETE_STEP:
            # Hard gate: never finalize step while a non-control GPU tool is still in flight.
            if self._active_step is None or self._in_flight_tool is not None:
                return False
            cand_out = decision.candidate_outputs or {}
            cand_hdl = decision.candidate_inproc_handles or {}
            if not cand_out and not cand_hdl:
                return False
            self._complete_active_step_locked(cand_out, cand_hdl)
            return True

        if decision.kind == DecisionKind.MARK_UNKNOWN:
            if self._active_step is None or self._in_flight_tool is not None:
                return False
            st = self._active_step
            err = decision.error or ErrorPayload(
                code=ErrorCode.UNKNOWN_STATE,
                step_id=st.progress.step_id,
                message=decision.reason or "Step entered unknown execution state.",
                hint="Reconcile this run before submitting new work.",
                retryable=False,
            )
            self._freeze_step_unknown_locked(st.progress.run_id, st.progress.step_id, err)
            return False

        if decision.kind == DecisionKind.FAIL_STEP:
            # Hard gate: never finalize failure while a GPU tool is still in flight.
            if self._active_step is None or self._in_flight_tool is not None:
                return False
            st = self._active_step
            err = decision.error or ErrorPayload(
                code=ErrorCode.BACKEND_FAILED,
                step_id=st.progress.step_id,
                message=decision.reason or "Step failed",
                retryable=True,
            )
            # Hard safety invariant [P0-4]: never release GPU token on uncertain execution until confirmed stopped.
            if st.must_freeze_unknown or st.uncertain_worker_id is not None:
                freeze_err = ErrorPayload(
                    code=ErrorCode.UNKNOWN_STATE,
                    step_id=st.progress.step_id,
                    message=f"Execution outcome uncertain; device frozen pending reconcile ({err.message}).",
                    hint="Call reconcile(probe | mark_failed) to resolve.",
                    retryable=False,
                    details=dict(err.details),
                )
                self._freeze_step_unknown_locked(st.progress.run_id, st.progress.step_id, freeze_err)
                return False
            self._fail_step_locked(st.progress.run_id, st.progress.step_id, err, runtime_state=st)
            return True

        return False

    def _select_step_locked(self, run_id: str, step_id: str) -> bool:
        """Hard gate before GPU dispatch: verify inputs, frozen resources, and step_cache."""
        if self._gpu_token_held or self._active_step is not None:
            return False
        frozen_dev, _ = self.queue.is_device_frozen()
        if frozen_dev:
            return False

        step_rec = self.queue.get_step(run_id, step_id)
        if step_rec is None or step_rec.status != StepStatus.READY:
            return False

        run = self.storage.get_run(run_id)
        if run is None or run.status in TERMINAL_RUN_STATUSES or run.status == RunStatus.CANCELLING:
            return False

        plan = self._plans.get(run_id) or run.plan
        self._plans[run_id] = plan
        frozen = plan.get_step(step_id)
        hw = self.probe.sample(device_id=self.config.device)
        device_name = hw.device_name or plan.device_name or "unknown"

        # 1. Verify resolved inputs: disk artifacts via sha256, or volatile in_process handles on a live worker
        resolved_inputs = step_rec.inputs or {}
        input_artifacts: dict[str, ArtifactRecord] = {}
        resolved_input_paths: dict[str, str] = {}
        resolved_input_handles: dict[str, str] = {}
        bound_worker_id: str | None = None
        alive_worker_ids = {w.worker_id for w in hw.alive_workers}

        for port, binding in frozen.inputs.items():
            mode = frozen.input_delivery.get(port, "artifact")
            if mode == "in_process":
                if not isinstance(binding, dict) or "from" not in binding:
                    self._fail_step_locked(
                        run_id,
                        step_id,
                        ErrorPayload(
                            code=ErrorCode.INVALID_INPUT,
                            step_id=step_id,
                            message=f"In-process input port {port!r} missing upstream step binding.",
                            retryable=False,
                        ),
                        frozen_step=frozen,
                        device_name=device_name,
                    )
                    return True
                src_step, src_port = binding["from"].split(".", 1)
                hdl_entry = self._inproc_handles.get((run_id, src_step, src_port))
                if not hdl_entry or str(hdl_entry.get("worker_id") or "") not in alive_worker_ids:
                    self._fail_step_locked(
                        run_id,
                        step_id,
                        ErrorPayload(
                            code=ErrorCode.BACKEND_FAILED,
                            step_id=step_id,
                            message=(
                                f"In-process handle for {src_step}.{src_port} is missing or its worker exited; "
                                "refusing to run on a different worker."
                            ),
                            hint="Resubmit the workflow or colocate: in_process group.",
                            retryable=False,
                        ),
                        frozen_step=frozen,
                        device_name=device_name,
                    )
                    return True
                hdl_wid = str(hdl_entry["worker_id"])
                if bound_worker_id is not None and bound_worker_id != hdl_wid:
                    self._fail_step_locked(
                        run_id,
                        step_id,
                        ErrorPayload(
                            code=ErrorCode.BACKEND_FAILED,
                            step_id=step_id,
                            message=(
                                f"Step {step_id!r} references in-process handles across different workers "
                                f"({bound_worker_id!r} vs {hdl_wid!r})."
                            ),
                            retryable=False,
                        ),
                        frozen_step=frozen,
                        device_name=device_name,
                    )
                    return True
                bound_worker_id = hdl_wid
                resolved_input_handles[port] = str(hdl_entry["handle_id"])
                continue

            aid = resolved_inputs.get(port)
            if not aid:
                self._fail_step_locked(
                    run_id,
                    step_id,
                    ErrorPayload(
                        code=ErrorCode.MISSING_RESOURCE,
                        step_id=step_id,
                        message=f"Missing resolved input artifact for port {port!r}.",
                        retryable=True,
                    ),
                    frozen_step=frozen,
                    device_name=device_name,
                )
                return True
            ok, art, reason = self.storage.verify_artifact_integrity(aid)
            if not ok or art is None:
                self._fail_step_locked(
                    run_id,
                    step_id,
                    ErrorPayload(
                        code=ErrorCode.MISSING_RESOURCE,
                        step_id=step_id,
                        message=f"Input artifact {aid!r} for port {port!r} failed integrity check: {reason}",
                        retryable=True,
                    ),
                    frozen_step=frozen,
                    device_name=device_name,
                )
                return True
            input_artifacts[port] = art
            resolved_input_paths[port] = str(self.storage.resolve_artifact_path(art))

        # 2. Verify frozen resources against on-disk digests (immune to registry hot reload)
        if not self.skip_resource_verification:
            ok_res, reasons = self.registry.verify_frozen_step_resources(frozen)
            if not ok_res:
                self._fail_step_locked(
                    run_id,
                    step_id,
                    ErrorPayload(
                        code=ErrorCode.MISSING_RESOURCE,
                        step_id=step_id,
                        message=f"Frozen resources missing or altered: {'; '.join(reasons)}",
                        hint="Run `cast pull` to restore frozen resources.",
                        retryable=True,
                        details={"reasons": reasons},
                    ),
                    frozen_step=frozen,
                    device_name=device_name,
                )
                return True

        # 3. Compute authoritative step_cache key and short-circuit on verified hit
        cache_key = compute_step_cache_key(
            input_artifacts=input_artifacts,
            model_id=frozen.model_id,
            implementation_id=frozen.implementation_id,
            package_version=frozen.package_version,
            weight_revision=frozen.weight_revision,
            env_lock_hash=frozen.env_lock_hash,
            config_or_template_hash=frozen.config_or_template_hash,
            effective_params=frozen.effective_params,
            device_name=device_name,
        )

        if self._step_allows_cache_lookup(frozen):
            cached = self.storage.get_step_cache(cache_key)
            if cached is not None:
                t_verify = time.monotonic()
                cached_arts: dict[str, ArtifactRecord] = {}
                all_found = True
                for port, aid in cached.outputs.items():
                    art = self.storage.get_artifact(aid)
                    if art is None:
                        all_found = False
                        break
                    cached_arts[port] = art

                if all_found and verify_cached_outputs(
                    frozen,
                    cached_arts,
                    self.config.artifacts_dir,
                    input_artifacts,
                    artifact_types=self.registry.artifact_types,
                ):
                    transfer_ms = int((time.monotonic() - t_verify) * 1000)
                    self._complete_step_cache_hit_locked(
                        run_id=run_id,
                        step_id=step_id,
                        frozen=frozen,
                        cache_key=cache_key,
                        cached_arts=cached_arts,
                        device_name=device_name,
                        transfer_ms=transfer_ms,
                    )
                    return True
                self.storage.delete_step_cache(cache_key)

        # 4. Acquire single-GPU execution token and prepare isolated temp output directory under temp_dir/steps
        now = utc_now_iso()
        steps_root = self.config.temp_dir / "steps"
        steps_root.mkdir(parents=True, exist_ok=True)
        temp_dir = (steps_root / f"step_{new_id('tmp')}").resolve()
        temp_dir.mkdir(parents=True, exist_ok=True)
        self._active_temp_dirs.add(temp_dir)

        self._gpu_token_held = True
        self._gpu_token_owner = (run_id, step_id)
        self._last_activity_mono = time.monotonic()

        if run.status == RunStatus.QUEUED:
            updated_run = self.storage.update_run(run_id, status=RunStatus.RUNNING, started_at=now)
            self.queue.mark_run_status(run_id, RunStatus.RUNNING)
            self._emit_run_status(updated_run)

        self.storage.update_step(run_id, step_id, status=StepStatus.RUNNING, started_at=now)
        self.queue.mark_step_status(run_id, step_id, StepStatus.RUNNING)
        self._emit_step_status(run_id, step_id, StepStatus.RUNNING)

        matched_worker = (
            next((w for w in hw.alive_workers if w.worker_id == bound_worker_id), None)
            if bound_worker_id
            else next(
                (w for w in hw.alive_workers if w.worker_config_hash == frozen.worker_config_hash),
                None,
            )
        )
        timeout_budget = self._run_timeouts.get(
            run_id,
            float(run.workflow.budget.timeout_sec or self.config.default_timeout_sec),
        )
        progress = ActiveStepProgress(
            run_id=run_id,
            step_id=step_id,
            frozen_step=frozen,
            resolved_input_paths=resolved_input_paths,
            resolved_input_handles=resolved_input_handles,
            bound_worker_id=bound_worker_id,
            output_dir=str(temp_dir),
            worker_id=matched_worker.worker_id if matched_worker else None,
            remaining_timeout_sec=timeout_budget,
        )
        st = _RuntimeStepState(
            progress=progress,
            temp_dir=temp_dir,
            input_artifacts=input_artifacts,
            cache_key=cache_key,
            device_name=device_name,
            deadline_mono=time.monotonic() + timeout_budget,
        )
        self._sample_step_peaks_locked(st)
        self._active_step = st
        return True

    def _complete_step_cache_hit_locked(
        self,
        *,
        run_id: str,
        step_id: str,
        frozen: FrozenStep,
        cache_key: str,
        cached_arts: dict[str, ArtifactRecord],
        device_name: str,
        transfer_ms: int,
    ) -> None:
        now = utc_now_iso()
        outputs_map = {p: a.artifact_id for p, a in cached_arts.items()}
        output_hashes = {p: a.sha256 for p, a in cached_arts.items()}

        run = self.storage.require_run(run_id)
        if run.status == RunStatus.QUEUED:
            updated_run = self.storage.update_run(run_id, status=RunStatus.RUNNING, started_at=now)
            self.queue.mark_run_status(run_id, RunStatus.RUNNING)
            self._emit_run_status(updated_run)

        self.storage.update_step(
            run_id,
            step_id,
            status=StepStatus.SUCCEEDED,
            cache_hit=True,
            outputs=outputs_map,
            started_at=now,
            finished_at=now,
        )
        self.storage.record_cache_hit(cache_key)
        self.storage.insert_execution_record(
            ExecutionRecord(
                run_id=run_id,
                step_id=step_id,
                device_name=device_name,
                backend_id=frozen.backend_id,
                model_id=frozen.model_id,
                package_version=frozen.package_version,
                implementation_id=frozen.implementation_id,
                weight_revision=frozen.weight_revision,
                env_lock_hash=frozen.env_lock_hash,
                instance_fingerprint=frozen.instance_fingerprint,
                effective_params=frozen.effective_params,
                output_hashes=output_hashes,
                status="succeeded",
                cache_hit=True,
                cold_load_ms=0,
                infer_ms=0,
                transfer_ms=transfer_ms,
                created_at=now,
            )
        )

        self.queue.mark_step_status(run_id, step_id, StepStatus.SUCCEEDED, outputs=outputs_map)
        self._emit_step_status(run_id, step_id, StepStatus.SUCCEEDED, extra={"cache_hit": True})
        self._unlock_downstream_or_finalize_run_locked(run_id, step_id)

    def _validate_tool_call_locked(self, call: ToolCall) -> ErrorPayload | None:
        """Hard validation gate on every ToolCall proposed by a SchedulingPolicy."""
        if not self.dispatcher.is_tool_declared(call.tool):
            return ErrorPayload(
                code=ErrorCode.INVALID_INPUT,
                step_id=call.step_id,
                message=f"Policy proposed undeclared tool {call.tool!r}.",
                retryable=False,
            )

        if call.tool in PROCESS_TOOLS:
            if call.tool != "worker_start":
                wid = call.worker_id or (str(call.args.get("worker_id")) if call.args.get("worker_id") else None)
                if not wid:
                    return ErrorPayload(
                        code=ErrorCode.INVALID_INPUT,
                        step_id=call.step_id,
                        message=f"Process tool {call.tool!r} requires a valid worker_id.",
                        retryable=False,
                    )
                try:
                    self.dispatcher.process_manager.get_worker(wid)
                except CastError as exc:
                    return exc.to_payload()
            return None

        # Native backend tool: verify target worker exists and matches tool owner backend
        owner_fn = getattr(self.dispatcher, "get_tool_owner_backend", None)
        tool_backend = owner_fn(call.tool) if callable(owner_fn) else None
        if not call.worker_id:
            return ErrorPayload(
                code=ErrorCode.INVALID_INPUT,
                step_id=call.step_id,
                message=f"Backend tool {call.tool!r} requires a target worker_id.",
                retryable=False,
            )
        try:
            worker = self.dispatcher.process_manager.get_worker(call.worker_id)
        except CastError as exc:
            return exc.to_payload()

        if tool_backend is not None and worker.backend_id != tool_backend:
            return ErrorPayload(
                code=ErrorCode.INVALID_INPUT,
                step_id=call.step_id,
                message=f"Tool {call.tool!r} belongs to backend {tool_backend!r}, not worker backend {worker.backend_id!r}.",
                retryable=False,
            )

        # If calling a non-control tool on a worker matching the active step's backend, enforce backend match
        if (
            self._active_step is not None
            and call.tool not in CONTROL_TOOLS
            and call.run_id == self._active_step.progress.run_id
            and worker.worker_config_hash == self._active_step.progress.frozen_step.worker_config_hash
            and tool_backend is not None
            and tool_backend != self._active_step.progress.frozen_step.backend_id
        ):
            return ErrorPayload(
                code=ErrorCode.INVALID_INPUT,
                step_id=call.step_id,
                message=f"Tool {call.tool!r} backend {tool_backend!r} does not match step backend "
                f"{self._active_step.progress.frozen_step.backend_id!r}.",
                retryable=False,
            )
        return None

    def _dispatch_tool_call_locked(self, decision: SchedulingDecision) -> None:
        call = decision.tool_call
        assert call is not None

        validation_err = self._validate_tool_call_locked(call)
        if validation_err is not None:
            if self._active_step is not None and self._in_flight_tool is None:
                self._fail_step_locked(
                    self._active_step.progress.run_id,
                    self._active_step.progress.step_id,
                    validation_err,
                    runtime_state=self._active_step,
                )
            return

        # Concurrent execution is strictly gated by CONTROL_TOOLS — never by policy metadata.
        is_control = call.tool in CONTROL_TOOLS and (
            self._in_flight_tool is not None
            or (call.run_id is not None and call.step_id is not None and (call.run_id, call.step_id) in self._cancelling_steps)
        )

        if not is_control and self._in_flight_tool is not None:
            return

        if not is_control and self._active_step is not None and call.run_id == self._active_step.progress.run_id:
            st = self._active_step
            # Enforce remaining step timeout budget on non-control tools
            remaining = max(1.0, st.deadline_mono - time.monotonic())
            call.timeout_sec = min(float(call.timeout_sec), remaining)

            # Persist pre-generated external prompt_id before submitting external async jobs
            if "prompt_id" in call.args and isinstance(call.args.get("prompt_id"), str) and not st.progress.external_job_id:
                prompt_id = call.args["prompt_id"] or str(uuid.uuid4()).lower()
                call.args["prompt_id"] = prompt_id
                if isinstance(call.args.get("client_id"), str):
                    st.progress.client_id = call.args["client_id"]
                st.progress.external_job_id = prompt_id
                self.storage.update_step(st.progress.run_id, st.progress.step_id, external_job_id=prompt_id)
                self.queue.mark_step_status(
                    st.progress.run_id,
                    st.progress.step_id,
                    StepStatus.RUNNING,
                    external_job_id=prompt_id,
                )

            st.in_flight_call = call
            st.progress.active_call_id = call.call_id

        if is_control:
            self._in_flight_control_tools[call.call_id] = call
        else:
            self._in_flight_tool = call

        def _on_progress(ev: ProgressEvent) -> None:
            self.events.publish(ev)

        def _run_tool() -> None:
            result = self.dispatcher.dispatch(call, on_progress=_on_progress)
            ev_kind = (
                WakeupEvent.TOOL_SUCCEEDED
                if result.status == ToolStatus.OK
                else WakeupEvent.TOOL_FAILED
            )
            self._enqueue_wakeup(
                ev_kind,
                {"tool_result": result, "tool_call": call, "is_control": is_control},
            )

        threading.Thread(
            target=_run_tool,
            name=f"cast-tool-{call.tool}-{call.call_id[:8]}",
            daemon=True,
        ).start()

    def _complete_active_step_locked(
        self,
        candidate_outputs: dict[str, str],
        candidate_inproc_handles: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Atomically verify disk outputs and/or in-process handles, publish artifacts, release consumed handles, unlock downstream."""
        st = self._active_step
        if st is None:
            return
        run_id = st.progress.run_id
        step_id = st.progress.step_id
        inproc_map = dict(candidate_inproc_handles or {})

        cur_step = self.queue.get_step(run_id, step_id)
        if cur_step is None or cur_step.status != StepStatus.RUNNING or (run_id, step_id) in self._cancelling_steps:
            self._cleanup_step_temp_locked(st.temp_dir)
            return

        # Hard containment gate: every candidate disk output file MUST reside inside this step's temp_dir.
        temp_root = st.temp_dir.resolve()
        for port_name, raw_path in candidate_outputs.items():
            resolved = Path(raw_path).resolve()
            if not resolved.is_relative_to(temp_root):
                self._fail_step_locked(
                    run_id,
                    step_id,
                    ErrorPayload(
                        code=ErrorCode.INVALID_OUTPUT,
                        step_id=step_id,
                        message=f"Candidate output path for port {port_name!r} escapes step temp_dir: {raw_path}",
                        retryable=False,
                    ),
                    runtime_state=st,
                )
                return

        t_transfer = time.monotonic()
        frozen = st.progress.frozen_step
        plan = self._plans.get(run_id) or self.storage.require_run(run_id).plan

        disk_ports = [
            p for p in frozen.output_specs if frozen.output_delivery.get(p, "artifact") in ("artifact", "both")
        ]
        inproc_ports = [
            p for p in frozen.output_specs if frozen.output_delivery.get(p, "artifact") in ("in_process", "both")
        ]

        try:
            verified: dict[str, VerifiedOutput] = {}
            if disk_ports:
                verified = verify_step_outputs(
                    frozen,
                    candidate_outputs,
                    st.input_artifacts,
                    artifact_types=self.registry.artifact_types,
                )
            for p in inproc_ports:
                if p not in inproc_map:
                    raise CastError(
                        ErrorCode.INVALID_OUTPUT,
                        f"Step {step_id!r} missing required in-process handle for port {p!r}.",
                        step_id=step_id,
                    )
                self._verify_inproc_handle_entry(frozen, p, inproc_map[p])
        except CastError as exc:
            self._fail_step_locked(run_id, step_id, exc.to_payload(), runtime_state=st)
            return

        now = utc_now_iso()
        transfer_ms = int((time.monotonic() - t_transfer) * 1000)

        exec_rec = ExecutionRecord(
            run_id=run_id,
            step_id=step_id,
            device_name=st.device_name,
            backend_id=frozen.backend_id,
            model_id=frozen.model_id,
            package_version=frozen.package_version,
            implementation_id=frozen.implementation_id,
            weight_revision=frozen.weight_revision,
            env_lock_hash=frozen.env_lock_hash,
            instance_fingerprint=frozen.instance_fingerprint,
            effective_params=frozen.effective_params,
            status="succeeded",
            cache_hit=False,
            cold_load_ms=st.progress.cold_load_ms,
            infer_ms=st.progress.infer_ms,
            transfer_ms=transfer_ms,
            peak_vram_mib=st.peak_vram_mib,
            peak_host_ram_mib=st.peak_host_ram_mib,
            created_at=now,
        )

        outputs_map: dict[str, str] = {}
        if verified:
            pending_items = [
                PendingOutputArtifact(
                    port=port,
                    local_path=v.path,
                    kind=v.kind,
                    artifact_type=v.artifact_type,
                    metadata=v.metadata,
                )
                for port, v in verified.items()
            ]
            upstream_cfg_hash = sha256_json(
                {
                    "instance_fingerprint": frozen.instance_fingerprint,
                    "effective_params": frozen.effective_params,
                    "inputs": {p: a.sha256 for p, a in sorted(st.input_artifacts.items())},
                }
            )
            cache_entry: StepCacheRecord | None = None
            if self._step_supports_cache(frozen):
                cache_entry = StepCacheRecord(
                    cache_key=st.cache_key,
                    model_id=frozen.model_id,
                    implementation_id=frozen.implementation_id,
                    package_version=frozen.package_version,
                    weight_revision=frozen.weight_revision,
                    env_lock_hash=frozen.env_lock_hash,
                    outputs={},
                    hit_count=0,
                    created_at=now,
                )
            published = self.storage.publish_step_outputs(
                run_id=run_id,
                step_id=step_id,
                pending_outputs=pending_items,
                upstream_config_hash=upstream_cfg_hash,
                cache_entry=cache_entry,
                execution_record=exec_rec,
                finished_at=now,
            )
            outputs_map = {p: rec.artifact_id for p, rec in published.items()}
        else:
            # Pure in_process step: zero disk artifacts and zero step_cache writes.
            self.storage.update_step(
                run_id,
                step_id,
                status=StepStatus.SUCCEEDED,
                outputs={},
                finished_at=now,
            )
            self.storage.insert_execution_record(exec_rec)

        # Register newly produced in-process handles with their exact downstream consumer sets from the frozen DAG.
        producer_wid = st.progress.worker_id or st.progress.bound_worker_id or ""
        for p in inproc_ports:
            consumers: set[str] = set()
            for ds in plan.steps:
                for dst_port, binding in ds.inputs.items():
                    if (
                        ds.input_delivery.get(dst_port) == "in_process"
                        and isinstance(binding, dict)
                        and binding.get("from") == f"{step_id}.{p}"
                    ):
                        consumers.add(ds.step_id)
            self._inproc_handles[(run_id, step_id, p)] = {
                "worker_id": producer_wid,
                "handle_id": str(inproc_map[p]["handle_id"]),
                "metadata": dict(inproc_map[p].get("metadata") or {}),
                "remaining_consumers": consumers,
            }

        # Drop any upstream in-process handles whose last consumer was this step.
        handles_to_drop: dict[str, list[str]] = {}
        for port, binding in frozen.inputs.items():
            if frozen.input_delivery.get(port) == "in_process" and isinstance(binding, dict) and "from" in binding:
                src_step, src_port = binding["from"].split(".", 1)
                hkey = (run_id, src_step, src_port)
                entry = self._inproc_handles.get(hkey)
                if entry is not None:
                    rem = entry.get("remaining_consumers")
                    if isinstance(rem, set):
                        rem.discard(step_id)
                        if not rem:
                            popped = self._inproc_handles.pop(hkey, None)
                            if popped and popped.get("worker_id") and popped.get("handle_id"):
                                handles_to_drop.setdefault(str(popped["worker_id"]), []).append(
                                    str(popped["handle_id"])
                                )
        for wid, hids in handles_to_drop.items():
            self._drop_inproc_handles_locked(wid, hids)

        self.queue.mark_step_status(run_id, step_id, StepStatus.SUCCEEDED, outputs=outputs_map)
        self._emit_step_status(run_id, step_id, StepStatus.SUCCEEDED, extra={"outputs": outputs_map})

        self._cleanup_step_temp_locked(st.temp_dir)
        self._release_gpu_token_if_owner(run_id, step_id)
        self._unlock_downstream_or_finalize_run_locked(run_id, step_id)

    def _unlock_downstream_or_finalize_run_locked(self, run_id: str, succeeded_step_id: str) -> None:
        now = utc_now_iso()
        run = self.storage.require_run(run_id)
        plan = self._plans.get(run_id) or run.plan

        any_failed = any(s.status == StepStatus.FAILED for s in run.steps)
        if any_failed:
            if not self.queue.get_in_flight_steps(run_id):
                first_err = next((s.error for s in run.steps if s.status == StepStatus.FAILED and s.error), None)
                updated = self.storage.update_run(
                    run_id,
                    status=RunStatus.FAILED,
                    error=first_err,
                    finished_at=now,
                )
                self.queue.mark_run_status(run_id, RunStatus.FAILED)
                self._plans.pop(run_id, None)
                self._run_timeouts.pop(run_id, None)
                self._emit_run_status(updated, close_stream=True)
            return

        step_outputs_by_id = {
            s.step_id: (s.outputs or {}) for s in self.storage.list_steps(run_id)
        }
        for succ_id in self.queue.get_newly_unlocked_steps(run_id, succeeded_step_id):
            frozen_succ = plan.get_step(succ_id)
            resolved_inputs: dict[str, str] = {}
            for port, binding in frozen_succ.inputs.items():
                if isinstance(binding, str):
                    resolved_inputs[port] = binding
                elif isinstance(binding, dict) and "from" in binding:
                    src_step, src_port = binding["from"].split(".", 1)
                    if frozen_succ.input_delivery.get(port) == "in_process":
                        hdl = self._inproc_handles.get((run_id, src_step, src_port)) or {}
                        resolved_inputs[port] = f"inproc:{hdl.get('worker_id', '')}:{hdl.get('handle_id', '')}"
                    else:
                        resolved_inputs[port] = step_outputs_by_id[src_step][src_port]

            self.storage.update_step(
                run_id,
                succ_id,
                status=StepStatus.READY,
                inputs=resolved_inputs,
                queued_at=now,
            )
            self.queue.mark_step_status(
                run_id,
                succ_id,
                StepStatus.READY,
                queued_at=now,
                inputs=resolved_inputs,
            )
            self._emit_step_status(run_id, succ_id, StepStatus.READY)

        if self.queue.all_steps_terminal(run_id):
            self._cleanup_run_inproc_handles_locked(run_id)
            updated = self.storage.update_run(run_id, status=RunStatus.SUCCEEDED, finished_at=now)
            self.queue.mark_run_status(run_id, RunStatus.SUCCEEDED)
            self._plans.pop(run_id, None)
            self._run_timeouts.pop(run_id, None)
            self._emit_run_status(updated, close_stream=True)

    def _freeze_step_unknown_locked(
        self,
        run_id: str,
        step_id: str,
        err: ErrorPayload,
    ) -> RunRecord:
        """Transition step & run into UNKNOWN and freeze target device until explicit reconcile."""
        self.storage.require_run(run_id)
        step_err = err.model_copy(update={"code": ErrorCode.UNKNOWN_STATE, "step_id": step_id, "retryable": False})
        self.storage.update_step(run_id, step_id, status=StepStatus.UNKNOWN, error=step_err)
        updated = self.storage.update_run(run_id, status=RunStatus.UNKNOWN, error=step_err)

        if not self.queue.has_run(run_id):
            self._plans[run_id] = updated.plan
            self.queue.register_run(updated)
        else:
            self.queue.mark_step_status(run_id, step_id, StepStatus.UNKNOWN)
            self.queue.mark_run_status(run_id, RunStatus.UNKNOWN)
        self.queue.set_device_frozen(True, run_id)

        if (
            self._active_step is not None
            and self._active_step.progress.run_id == run_id
            and self._active_step.progress.step_id == step_id
        ):
            self._cleanup_step_temp_locked(self._active_step.temp_dir)
        self._release_gpu_token_if_owner(run_id, step_id)
        self._emit_step_status(run_id, step_id, StepStatus.UNKNOWN)
        self._emit_run_status(updated)
        return updated

    def _fail_step_locked(
        self,
        run_id: str,
        step_id: str,
        error: ErrorPayload,
        *,
        runtime_state: _RuntimeStepState | None = None,
        frozen_step: FrozenStep | None = None,
        device_name: str | None = None,
    ) -> None:
        """Mark failed step, propagate SKIPPED to all unstarted steps, wait for in-flight branches."""
        cur = self.queue.get_step(run_id, step_id)
        if cur is not None and cur.status in TERMINAL_STEP_STATUSES:
            return
        if (run_id, step_id) in self._cancelling_steps:
            return

        now = utc_now_iso()
        step_err = error.model_copy(update={"step_id": step_id})
        self.storage.update_step(
            run_id,
            step_id,
            status=StepStatus.FAILED,
            error=step_err,
            finished_at=now,
        )
        self.queue.mark_step_status(run_id, step_id, StepStatus.FAILED)
        self._emit_step_status(run_id, step_id, StepStatus.FAILED, extra={"error": step_err.model_dump(mode="json")})

        frozen = runtime_state.progress.frozen_step if runtime_state else frozen_step
        if frozen is not None:
            self.storage.insert_execution_record(
                ExecutionRecord(
                    run_id=run_id,
                    step_id=step_id,
                    device_name=(runtime_state.device_name if runtime_state else device_name) or "unknown",
                    backend_id=frozen.backend_id,
                    model_id=frozen.model_id,
                    package_version=frozen.package_version,
                    implementation_id=frozen.implementation_id,
                    weight_revision=frozen.weight_revision,
                    env_lock_hash=frozen.env_lock_hash,
                    instance_fingerprint=frozen.instance_fingerprint,
                    effective_params=frozen.effective_params,
                    status="failed",
                    cache_hit=False,
                    cold_load_ms=runtime_state.progress.cold_load_ms if runtime_state else 0,
                    infer_ms=runtime_state.progress.infer_ms if runtime_state else 0,
                    peak_vram_mib=runtime_state.peak_vram_mib if runtime_state else None,
                    peak_host_ram_mib=runtime_state.peak_host_ram_mib if runtime_state else None,
                    error_code=step_err.code.value,
                    error_message=step_err.message,
                    created_at=now,
                )
            )

        if runtime_state is not None:
            self._cleanup_step_temp_locked(runtime_state.temp_dir)
        self._release_gpu_token_if_owner(run_id, step_id)

        skip_err = ErrorPayload(
            code=step_err.code,
            message=f"Skipped because step {step_id!r} failed: {step_err.message}",
            retryable=False,
            details={"failed_step_id": step_id},
        )
        for sid in self.queue.get_unstarted_steps(run_id):
            self.storage.update_step(
                run_id,
                sid,
                status=StepStatus.SKIPPED,
                error=skip_err.model_copy(update={"step_id": sid}),
                finished_at=now,
            )
            self.queue.mark_step_status(run_id, sid, StepStatus.SKIPPED)
            self._emit_step_status(run_id, sid, StepStatus.SKIPPED)

        if not self.queue.get_in_flight_steps(run_id):
            self._cleanup_run_inproc_handles_locked(run_id)
            updated = self.storage.update_run(
                run_id,
                status=RunStatus.FAILED,
                error=step_err,
                finished_at=now,
            )
            self.queue.mark_run_status(run_id, RunStatus.FAILED)
            self._plans.pop(run_id, None)
            self._run_timeouts.pop(run_id, None)
            self._emit_run_status(updated, close_stream=True)

    # ------------------------------------------------------------------
    # Explicit reconcile helpers (`probe` / `mark_failed`)
    # ------------------------------------------------------------------

    def _reconcile_probe_locked(
        self,
        run: RunRecord,
        unknown_steps: list[StepRecord],
    ) -> dict[str, Any]:
        """Probe external job status. Keeps `unknown` & device frozen when outcome cannot be confirmed."""
        hw = self.probe.sample(device_id=self.config.device)
        alive_by_hash = {w.worker_config_hash: w for w in hw.alive_workers}
        now = utc_now_iso()

        resolved_all = True
        any_failed = False
        first_err: ErrorPayload | None = None

        for step in unknown_steps:
            worker = alive_by_hash.get(step.worker_config_hash)
            if worker is None or not step.external_job_id or step.backend_id != "comfyui":
                resolved_all = False
                continue

            probe_res = self.dispatcher.dispatch(
                ToolCall(
                    tool="comfyui_await_prompt",
                    worker_id=worker.worker_id,
                    run_id=run.run_id,
                    step_id=step.step_id,
                    args={"prompt_id": step.external_job_id, "client_id": new_id("rec")},
                    timeout_sec=3.0,
                )
            )
            if probe_res.status != ToolStatus.OK or not isinstance(probe_res.result, dict):
                resolved_all = False
                continue

            ext_status = str(probe_res.result.get("external_status") or "").lower()
            frozen = run.plan.get_step(step.step_id)

            if ext_status == "succeeded":
                output_refs = probe_res.result.get("output_refs") or {}
                steps_root = self.config.temp_dir / "steps"
                steps_root.mkdir(parents=True, exist_ok=True)
                temp_dir = (steps_root / f"reconcile_{new_id('tmp')}").resolve()
                temp_dir.mkdir(parents=True, exist_ok=True)
                self._active_temp_dirs.add(temp_dir)
                try:
                    tpl = frozen.bound_resources.get("template") or {}
                    port_mapping = (
                        tpl.get("output_node_mapping")
                        or {
                            p: {"node_id": str(s["node_id"])}
                            for p, s in frozen.output_specs.items()
                            if isinstance(s, dict) and s.get("node_id")
                        }
                    )
                    fetch_res = self.dispatcher.dispatch(
                        ToolCall(
                            tool="comfyui_fetch_outputs",
                            worker_id=worker.worker_id,
                            run_id=run.run_id,
                            step_id=step.step_id,
                            args={
                                "output_refs": output_refs,
                                "port_mapping": port_mapping,
                                "output_dir": str(temp_dir),
                            },
                            timeout_sec=60.0,
                        )
                    )
                    if fetch_res.status != ToolStatus.OK or not isinstance(fetch_res.result, dict):
                        resolved_all = False
                        continue
                    cand_outputs = fetch_res.result.get("outputs") or {}
                    for out_port, raw_path in cand_outputs.items():
                        resolved_out = Path(str(raw_path)).resolve()
                        if not resolved_out.is_relative_to(temp_dir):
                            raise CastError(
                                ErrorCode.INVALID_OUTPUT,
                                f"Reconciled output path for port {out_port!r} escapes step temp_dir.",
                                step_id=step.step_id,
                            )
                    in_arts = {
                        p: self.storage.require_artifact(aid)
                        for p, aid in (step.inputs or {}).items()
                    }
                    verified = verify_step_outputs(
                        frozen,
                        cand_outputs,
                        in_arts,
                        artifact_types=self.registry.artifact_types,
                    )
                    pending = [
                        PendingOutputArtifact(
                            port=p,
                            local_path=v.path,
                            kind=v.kind,
                            artifact_type=v.artifact_type,
                            metadata=v.metadata,
                        )
                        for p, v in verified.items()
                    ]
                    rec_dev = hw.device_name or run.plan.device_name or "unknown"
                    exec_rec = ExecutionRecord(
                        run_id=run.run_id,
                        step_id=step.step_id,
                        device_name=rec_dev,
                        backend_id=frozen.backend_id,
                        model_id=frozen.model_id,
                        package_version=frozen.package_version,
                        implementation_id=frozen.implementation_id,
                        weight_revision=frozen.weight_revision,
                        env_lock_hash=frozen.env_lock_hash,
                        instance_fingerprint=frozen.instance_fingerprint,
                        effective_params=frozen.effective_params,
                        status="succeeded",
                        cache_hit=False,
                        created_at=now,
                    )
                    reconcile_cache_key = compute_step_cache_key(
                        input_artifacts=in_arts,
                        model_id=frozen.model_id,
                        implementation_id=frozen.implementation_id,
                        package_version=frozen.package_version,
                        weight_revision=frozen.weight_revision,
                        env_lock_hash=frozen.env_lock_hash,
                        config_or_template_hash=frozen.config_or_template_hash,
                        effective_params=frozen.effective_params,
                        device_name=rec_dev,
                    )
                    reconcile_cache_entry = StepCacheRecord(
                        cache_key=reconcile_cache_key,
                        outputs={},
                        device_name=rec_dev,
                        model_id=frozen.model_id,
                        implementation_id=frozen.implementation_id,
                        package_version=frozen.package_version,
                        weight_revision=frozen.weight_revision,
                        env_lock_hash=frozen.env_lock_hash,
                        config_or_template_hash=frozen.config_or_template_hash,
                        created_at=now,
                        last_hit_at=now,
                    )
                    published = self.storage.publish_step_outputs(
                        run_id=run.run_id,
                        step_id=step.step_id,
                        pending_outputs=pending,
                        execution_record=exec_rec,
                        cache_entry=reconcile_cache_entry,
                        finished_at=now,
                    )
                    out_map = {p: rec.artifact_id for p, rec in published.items()}
                    self.queue.mark_step_status(run.run_id, step.step_id, StepStatus.SUCCEEDED, outputs=out_map)
                    self._emit_step_status(run.run_id, step.step_id, StepStatus.SUCCEEDED)
                except CastError as exc:
                    any_failed = True
                    first_err = exc.to_payload()
                    self._record_reconciled_step_failed_locked(run, step, first_err, hw.device_name, now)
                finally:
                    self._cleanup_step_temp_locked(temp_dir)
            elif ext_status in {"failed", "interrupted"}:
                any_failed = True
                err = ErrorPayload(
                    code=ErrorCode.BACKEND_FAILED,
                    step_id=step.step_id,
                    message=f"Reconcile probe confirmed external job {step.external_job_id} ended with {ext_status!r}.",
                    retryable=True,
                )
                first_err = first_err or err
                self._record_reconciled_step_failed_locked(run, step, err, hw.device_name, now)
            else:
                resolved_all = False

        if not resolved_all:
            refreshed = self.storage.require_run(run.run_id)
            frozen_flag, frozen_by = self.queue.is_device_frozen()
            return {
                "run": refreshed.model_dump(mode="json"),
                "reconciled": False,
                "device_frozen": frozen_flag,
                "frozen_by_run_id": frozen_by,
            }

        if any_failed:
            for sid in self.queue.get_unstarted_steps(run.run_id):
                skip_err = ErrorPayload(
                    code=ErrorCode.BACKEND_FAILED,
                    step_id=sid,
                    message="Skipped after reconciled step failure.",
                    retryable=False,
                )
                self.storage.update_step(run.run_id, sid, status=StepStatus.SKIPPED, error=skip_err, finished_at=now)
                self.queue.mark_step_status(run.run_id, sid, StepStatus.SKIPPED)
            updated = self.storage.update_run(run.run_id, status=RunStatus.FAILED, error=first_err, finished_at=now)
            self.queue.mark_run_status(run.run_id, RunStatus.FAILED)
            self._plans.pop(run.run_id, None)
            self._run_timeouts.pop(run.run_id, None)
            self._emit_run_status(updated, close_stream=True)
        else:
            updated_steps = self.storage.list_steps(run.run_id)
            all_done = all(s.status in TERMINAL_STEP_STATUSES for s in updated_steps)
            if all_done:
                updated = self.storage.update_run(run.run_id, status=RunStatus.SUCCEEDED, clear_error=True, finished_at=now)
                self.queue.mark_run_status(run.run_id, RunStatus.SUCCEEDED)
                self._plans.pop(run.run_id, None)
                self._run_timeouts.pop(run.run_id, None)
                self._emit_run_status(updated, close_stream=True)
            else:
                updated = self.storage.update_run(run.run_id, status=RunStatus.QUEUED, clear_error=True)
                self.queue.mark_run_status(run.run_id, RunStatus.QUEUED)
                for s in unknown_steps:
                    self._unlock_downstream_or_finalize_run_locked(run.run_id, s.step_id)
                updated = self.storage.require_run(run.run_id)
                self._emit_run_status(updated)
                self._enqueue_wakeup(WakeupEvent.RUN_QUEUED, {"run_id": run.run_id})

        frozen_flag, frozen_by = self.queue.is_device_frozen()
        if not frozen_flag:
            self._enqueue_wakeup(WakeupEvent.PERIODIC_CHECK)
        return {
            "run": updated.model_dump(mode="json"),
            "reconciled": True,
            "device_frozen": frozen_flag,
            "frozen_by_run_id": frozen_by,
        }

    def _reconcile_mark_failed_locked(
        self,
        run: RunRecord,
        unknown_steps: list[StepRecord],
    ) -> dict[str, Any]:
        """Confirm/terminate any surviving workers for unknown steps before unfreezing device."""
        hw = self.probe.sample(device_id=self.config.device)
        alive_by_hash = {w.worker_config_hash: w for w in hw.alive_workers}
        now = utc_now_iso()

        # [P0-6] Must verify worker_terminate actually confirmed process exit before unfreezing!
        terminated_wids: set[str] = set()
        for step in unknown_steps:
            worker = alive_by_hash.get(step.worker_config_hash)
            if worker is not None and worker.worker_id not in terminated_wids:
                term_res = self.dispatcher.dispatch(
                    ToolCall(
                        tool="worker_terminate",
                        worker_id=worker.worker_id,
                        run_id=run.run_id,
                        step_id=step.step_id,
                        args={"grace_sec": 3.0},
                        timeout_sec=15.0,
                    )
                )
                if term_res.status != ToolStatus.OK or not bool((term_res.result or {}).get("terminated")):
                    reason = term_res.error.message if term_res.error else "worker did not confirm termination"
                    raise CastError(
                        ErrorCode.BACKEND_FAILED,
                        f"Cannot unfreeze device: failed to confirm termination of worker {worker.worker_id!r} ({reason}).",
                        step_id=step.step_id,
                        hint="Terminate the lingering worker process and retry reconcile --action mark-failed.",
                        details={"worker_id": worker.worker_id, "run_id": run.run_id},
                    )
                terminated_wids.add(worker.worker_id)

        err = ErrorPayload(
            code=ErrorCode.UNKNOWN_STATE,
            message="Unknown run explicitly marked failed during reconciliation; device unfrozen.",
            retryable=True,
        )
        for step in unknown_steps:
            self._record_reconciled_step_failed_locked(
                run,
                step,
                err.model_copy(update={"step_id": step.step_id}),
                hw.device_name,
                now,
            )

        for sid in self.queue.get_unstarted_steps(run.run_id):
            skip_err = ErrorPayload(
                code=ErrorCode.UNKNOWN_STATE,
                step_id=sid,
                message="Skipped after unknown run was reconciled as failed.",
                retryable=False,
            )
            self.storage.update_step(run.run_id, sid, status=StepStatus.SKIPPED, error=skip_err, finished_at=now)
            self.queue.mark_step_status(run.run_id, sid, StepStatus.SKIPPED)
            self._emit_step_status(run.run_id, sid, StepStatus.SKIPPED)

        updated = self.storage.update_run(
            run.run_id,
            status=RunStatus.FAILED,
            error=err,
            finished_at=now,
        )
        self.queue.mark_run_status(run.run_id, RunStatus.FAILED)
        self._plans.pop(run.run_id, None)
        self._run_timeouts.pop(run.run_id, None)
        self._emit_run_status(updated, close_stream=True)

        frozen_flag, frozen_by = self.queue.is_device_frozen()
        self._enqueue_wakeup(WakeupEvent.PERIODIC_CHECK)
        return {
            "run": updated.model_dump(mode="json"),
            "reconciled": True,
            "device_frozen": frozen_flag,
            "frozen_by_run_id": frozen_by,
        }

    def _record_reconciled_step_failed_locked(
        self,
        run: RunRecord,
        step: StepRecord,
        err: ErrorPayload,
        device_name: str,
        now: str,
    ) -> None:
        frozen = run.plan.get_step(step.step_id)
        self.storage.update_step(
            run.run_id,
            step.step_id,
            status=StepStatus.FAILED,
            error=err,
            finished_at=now,
        )
        self.queue.mark_step_status(run.run_id, step.step_id, StepStatus.FAILED)
        self._emit_step_status(run.run_id, step.step_id, StepStatus.FAILED)
        self.storage.insert_execution_record(
            ExecutionRecord(
                run_id=run.run_id,
                step_id=step.step_id,
                device_name=device_name or run.plan.device_name or "unknown",
                backend_id=frozen.backend_id,
                model_id=frozen.model_id,
                package_version=frozen.package_version,
                implementation_id=frozen.implementation_id,
                weight_revision=frozen.weight_revision,
                env_lock_hash=frozen.env_lock_hash,
                instance_fingerprint=frozen.instance_fingerprint,
                effective_params=frozen.effective_params,
                status="failed",
                cache_hit=False,
                error_code=err.code.value,
                error_message=err.message,
                created_at=now,
            )
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sample_step_peaks_locked(self, st: _RuntimeStepState) -> None:
        hw = self.probe.sample(device_id=self.config.device)
        if hw.vram_used_mib is not None:
            st.peak_vram_mib = max(st.peak_vram_mib or 0, hw.vram_used_mib)
        if hw.host_ram_total_mib is not None and hw.host_ram_available_mib is not None:
            used_ram = max(0, hw.host_ram_total_mib - hw.host_ram_available_mib)
            st.peak_host_ram_mib = max(st.peak_host_ram_mib or 0, used_ram)

    def _release_gpu_token_if_owner(self, run_id: str, step_id: str) -> None:
        if self._gpu_token_owner == (run_id, step_id):
            self._gpu_token_held = False
            self._gpu_token_owner = None
            self._active_step = None
            self._last_activity_mono = time.monotonic()

    def _cleanup_step_temp_locked(self, temp_dir: Path) -> None:
        self._active_temp_dirs.discard(temp_dir)
        _rmtree_safe(temp_dir)

    def _emit_run_status(self, run: RunRecord, *, close_stream: bool = False) -> None:
        self.events.publish(
            ProgressEvent(
                run_id=run.run_id,
                event_type="run_status",
                message=f"Run status: {run.status.value}",
                payload={
                    "status": run.status.value,
                    "error": run.error.model_dump(mode="json") if run.error else None,
                },
            ),
            close_stream=False,
        )
        if close_stream:
            self.events.publish(
                ProgressEvent(
                    run_id=run.run_id,
                    event_type="done",
                    message=f"Run finished with status {run.status.value}",
                    payload={"status": run.status.value},
                ),
                close_stream=True,
            )

    def _emit_step_status(
        self,
        run_id: str,
        step_id: str,
        status: StepStatus,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"status": status.value}
        if extra:
            payload.update(extra)
        self.events.publish(
            ProgressEvent(
                run_id=run_id,
                step_id=step_id,
                event_type="step_status",
                message=f"Step {step_id} -> {status.value}",
                payload=payload,
            )
        )
