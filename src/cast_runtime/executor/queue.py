"""Cross-workflow queue maintaining DAG adjacency and read-only QueueSnapshot views."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable

from cast_runtime.models import (
    AliveWorkerInfo,
    NON_TERMINAL_RUN_STATUSES,
    QueueSnapshot,
    QueuedStepView,
    RunRecord,
    RunStatus,
    StepRecord,
    StepStatus,
    utc_now_iso,
)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass
class _QueuedRunEntry:
    run_id: str
    status: RunStatus
    order_seq: int
    steps: dict[str, StepRecord] = field(default_factory=dict)
    predecessors: dict[str, list[str]] = field(default_factory=dict)
    successors: dict[str, list[str]] = field(default_factory=dict)
    step_order: list[str] = field(default_factory=list)
    priority: int = 0


class WorkflowQueue:
    """In-memory cross-workflow queue deriving predecessor/successor DAG from depends_on."""

    def __init__(self) -> None:
        self._runs: dict[str, _QueuedRunEntry] = {}
        self._seq: int = 0
        self._ready_seq: dict[tuple[str, str], int] = {}
        self._device_frozen: bool = False
        self._frozen_by_run_id: str | None = None

    def register_run(self, run: RunRecord, *, priority: int = 0) -> None:
        """Register or refresh a non-terminal run and build bidirectional adjacency."""
        self._seq += 1
        steps_map: dict[str, StepRecord] = {}
        preds: dict[str, list[str]] = {}
        succs: dict[str, list[str]] = {}
        order: list[str] = []

        for step in run.steps:
            steps_map[step.step_id] = step.model_copy(deep=True)
            preds[step.step_id] = list(step.depends_on)
            succs.setdefault(step.step_id, [])
            order.append(step.step_id)

        for step_id, dep_list in preds.items():
            for dep in dep_list:
                succs.setdefault(dep, []).append(step_id)

        entry = _QueuedRunEntry(
            run_id=run.run_id,
            status=run.status,
            order_seq=self._seq,
            steps=steps_map,
            predecessors=preds,
            successors=succs,
            step_order=order,
            priority=priority,
        )
        self._runs[run.run_id] = entry

        for step_id in order:
            if steps_map[step_id].status == StepStatus.READY:
                self._assign_ready_seq(run.run_id, step_id)

        if run.status == RunStatus.UNKNOWN:
            self.set_device_frozen(True, run.run_id)

    def remove_run(self, run_id: str) -> None:
        entry = self._runs.pop(run_id, None)
        if entry is None:
            return
        for step_id in entry.steps:
            self._ready_seq.pop((run_id, step_id), None)
        if self._frozen_by_run_id == run_id:
            self._recompute_freeze()

    def has_run(self, run_id: str) -> bool:
        return run_id in self._runs

    def get_run_status(self, run_id: str) -> RunStatus | None:
        entry = self._runs.get(run_id)
        return entry.status if entry else None

    def get_step(self, run_id: str, step_id: str) -> StepRecord | None:
        entry = self._runs.get(run_id)
        if entry is None:
            return None
        return entry.steps.get(step_id)

    def get_predecessors(self, run_id: str, step_id: str) -> list[str]:
        entry = self._runs.get(run_id)
        if entry is None:
            return []
        return list(entry.predecessors.get(step_id, ()))

    def get_successors(self, run_id: str, step_id: str) -> list[str]:
        entry = self._runs.get(run_id)
        if entry is None:
            return []
        return list(entry.successors.get(step_id, ()))

    def mark_run_status(self, run_id: str, status: RunStatus) -> None:
        entry = self._runs.get(run_id)
        if entry is None:
            return
        prev_status = entry.status
        entry.status = status
        if status == RunStatus.UNKNOWN:
            self.set_device_frozen(True, run_id)
        elif status not in NON_TERMINAL_RUN_STATUSES:
            self.remove_run(run_id)
        elif prev_status == RunStatus.UNKNOWN or self._frozen_by_run_id == run_id:
            self._recompute_freeze()

    def mark_step_status(
        self,
        run_id: str,
        step_id: str,
        status: StepStatus,
        *,
        queued_at: str | None = None,
        inputs: dict[str, str] | None = None,
        outputs: dict[str, str] | None = None,
        external_job_id: str | None = None,
    ) -> None:
        entry = self._runs.get(run_id)
        if entry is None or step_id not in entry.steps:
            return
        step = entry.steps[step_id]
        step.status = status
        if queued_at is not None:
            step.queued_at = queued_at
        if inputs is not None:
            step.inputs = dict(inputs)
        if outputs is not None:
            step.outputs = dict(outputs)
        if external_job_id is not None:
            step.external_job_id = external_job_id

        if status == StepStatus.READY:
            self._assign_ready_seq(run_id, step_id)
        else:
            self._ready_seq.pop((run_id, step_id), None)

    def get_root_steps(self, run_id: str) -> list[str]:
        """Return steps with no predecessors that are still pending."""
        entry = self._runs.get(run_id)
        if entry is None:
            return []
        return [
            sid
            for sid in entry.step_order
            if not entry.predecessors.get(sid)
            and entry.steps[sid].status == StepStatus.PENDING
        ]

    def get_newly_unlocked_steps(self, run_id: str, succeeded_step_id: str) -> list[str]:
        """Return direct successors of succeeded_step_id whose predecessors all succeeded."""
        entry = self._runs.get(run_id)
        if entry is None or entry.status in {RunStatus.CANCELLING, RunStatus.CANCELLED, RunStatus.FAILED}:
            return []
        unlocked: list[str] = []
        for succ_id in entry.successors.get(succeeded_step_id, ()):
            succ = entry.steps.get(succ_id)
            if succ is None or succ.status != StepStatus.PENDING:
                continue
            deps = entry.predecessors.get(succ_id, ())
            if all(entry.steps[d].status == StepStatus.SUCCEEDED for d in deps):
                unlocked.append(succ_id)
        return unlocked

    def get_unstarted_steps(self, run_id: str) -> list[str]:
        """Return all steps in PENDING or READY state (candidates for SKIPPED)."""
        entry = self._runs.get(run_id)
        if entry is None:
            return []
        return [
            sid
            for sid in entry.step_order
            if entry.steps[sid].status in {StepStatus.PENDING, StepStatus.READY}
        ]

    def get_in_flight_steps(self, run_id: str) -> list[str]:
        """Return steps currently executing or cancelling."""
        entry = self._runs.get(run_id)
        if entry is None:
            return []
        return [
            sid
            for sid in entry.step_order
            if entry.steps[sid].status in {StepStatus.RUNNING, StepStatus.CANCELLING}
        ]

    def all_steps_terminal(self, run_id: str) -> bool:
        entry = self._runs.get(run_id)
        if entry is None:
            return True
        terminal = {
            StepStatus.SUCCEEDED,
            StepStatus.FAILED,
            StepStatus.SKIPPED,
            StepStatus.CANCELLED,
        }
        return all(s.status in terminal for s in entry.steps.values())

    def set_device_frozen(self, frozen: bool, run_id: str | None = None) -> None:
        self._device_frozen = frozen
        self._frozen_by_run_id = run_id if frozen else None

    def is_device_frozen(self) -> tuple[bool, str | None]:
        return self._device_frozen, self._frozen_by_run_id

    def _recompute_freeze(self) -> None:
        for run_id, entry in self._runs.items():
            if entry.status == RunStatus.UNKNOWN:
                self._device_frozen = True
                self._frozen_by_run_id = run_id
                return
        self._device_frozen = False
        self._frozen_by_run_id = None

    def _assign_ready_seq(self, run_id: str, step_id: str) -> None:
        key = (run_id, step_id)
        if key not in self._ready_seq:
            self._seq += 1
            self._ready_seq[key] = self._seq

    def has_active_work(self) -> bool:
        for entry in self._runs.values():
            if entry.status in {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.CANCELLING}:
                return True
        return False

    def ready_steps(self, *, now: datetime | None = None) -> list[QueuedStepView]:
        """Return ready steps ordered deterministically by FIFO (queued_at, sequence)."""
        ref_now = now or datetime.now(timezone.utc)
        items: list[tuple[tuple[str, int], QueuedStepView]] = []
        for entry in self._runs.values():
            if entry.status not in {RunStatus.QUEUED, RunStatus.RUNNING}:
                continue
            for sid in entry.step_order:
                step = entry.steps[sid]
                if step.status != StepStatus.READY:
                    continue
                sort_key = (step.queued_at or "", self._ready_seq.get((entry.run_id, sid), 0))
                items.append((sort_key, self._to_step_view(entry, step, ref_now)))
        items.sort(key=lambda pair: pair[0])
        return [view for _, view in items]

    def build_snapshot(
        self,
        alive_workers: Iterable[AliveWorkerInfo] = (),
        *,
        now: datetime | None = None,
    ) -> QueueSnapshot:
        """Build an immutable read-only QueueSnapshot for planners and scheduling policies."""
        ref_now = now or datetime.now(timezone.utc)
        running: list[QueuedStepView] = []
        pending: list[QueuedStepView] = []
        queued_runs: list[str] = []
        pulling_runs: list[str] = []

        ordered_entries = sorted(self._runs.values(), key=lambda e: e.order_seq)
        for entry in ordered_entries:
            if entry.status == RunStatus.PULLING:
                pulling_runs.append(entry.run_id)
            elif entry.status in {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.CANCELLING}:
                queued_runs.append(entry.run_id)

            for sid in entry.step_order:
                step = entry.steps[sid]
                if step.status in {StepStatus.RUNNING, StepStatus.CANCELLING}:
                    running.append(self._to_step_view(entry, step, ref_now))
                elif step.status == StepStatus.PENDING:
                    pending.append(self._to_step_view(entry, step, ref_now))

        return QueueSnapshot(
            sampled_at=utc_now_iso(),
            device_frozen=self._device_frozen,
            frozen_by_run_id=self._frozen_by_run_id,
            running_steps=running,
            ready_steps=self.ready_steps(now=ref_now),
            pending_steps=pending,
            queued_run_ids=queued_runs,
            pulling_run_ids=pulling_runs,
            alive_workers=[w.model_copy(deep=True) for w in alive_workers],
        )

    @staticmethod
    def _to_step_view(
        entry: _QueuedRunEntry,
        step: StepRecord,
        ref_now: datetime,
    ) -> QueuedStepView:
        wait_sec = 0.0
        q_dt = _parse_iso(step.queued_at)
        if q_dt is not None:
            wait_sec = max(0.0, round((ref_now - q_dt).total_seconds(), 3))
        return QueuedStepView(
            run_id=entry.run_id,
            step_id=step.step_id,
            status=step.status,
            model_id=step.model_id,
            implementation_id=step.implementation_id,
            backend_id=step.backend_id,
            env_profile_id=step.env_profile_id,
            worker_config_hash=step.worker_config_hash,
            instance_fingerprint=step.instance_fingerprint,
            depends_on=list(entry.predecessors.get(step.step_id, ())),
            successors=list(entry.successors.get(step.step_id, ())),
            queued_at=step.queued_at,
            wait_sec=wait_sec,
            priority=entry.priority,
        )
