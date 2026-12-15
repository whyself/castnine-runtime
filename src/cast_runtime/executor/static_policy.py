"""Demo deterministic static scheduling policy (strictly decoupled from ExecutorEngine).

Implements SchedulingPolicy purely from read-only snapshots and step tool history:
- FIFO selection across ready steps (bypassing VRAM pre-check for cache hits)
- Hot reuse when worker_config_hash and instance_fingerprint match
- Release-before-terminate eviction across model/backend switches guided by VRAM probe
  (including freeing/reclaiming resident same-config ComfyUI workers under VRAM pressure)
- Safe uncertain-execution handling (terminate Diffusers worker or freeze unknown ComfyUI)
- Deterministic default tool sequences for Diffusers and ComfyUI
- Concurrent cooperative cancellation with worker_terminate escalation
- Idle timeout release and termination
"""

from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path
from typing import Any

from cast_runtime.errors import ErrorCode, ErrorPayload
from cast_runtime.executor.policy import (
    ActiveStepProgress,
    DecisionKind,
    SchedulingContext,
    SchedulingDecision,
    StepToolEvent,
    WakeupEvent,
)
from cast_runtime.models import (
    AliveWorkerInfo,
    FrozenStep,
    ToolCall,
    ToolResult,
    ToolStatus,
    new_id,
)

_RELEASE_TOOLS: frozenset[str] = frozenset({"diffusers_release", "comfyui_free"})
_CANCEL_TOOLS: frozenset[str] = frozenset({"diffusers_cancel", "comfyui_interrupt"})


def _step_key(run_id: str, step_id: str) -> str:
    return f"{run_id}:{step_id}"


def _required_vram_mib(step: FrozenStep | None) -> int | None:
    if step is None or not isinstance(step.resource_estimate, dict):
        return None
    val = step.resource_estimate.get("vram_mib")
    return int(val) if isinstance(val, (int, float)) and val > 0 else None


def _bounded_timeout(active: ActiveStepProgress, default_sec: float) -> float:
    return max(1.0, min(default_sec, float(active.remaining_timeout_sec)))


def _release_tool_for_worker(
    worker: AliveWorkerInfo,
    *,
    run_id: str | None = None,
    step_id: str | None = None,
    timeout_sec: float = 30.0,
) -> ToolCall | None:
    if worker.backend_id == "diffusers":
        return ToolCall(
            tool="diffusers_release",
            worker_id=worker.worker_id,
            run_id=run_id,
            step_id=step_id,
            args={},
            timeout_sec=timeout_sec,
        )
    if worker.backend_id == "comfyui":
        return ToolCall(
            tool="comfyui_free",
            worker_id=worker.worker_id,
            run_id=run_id,
            step_id=step_id,
            args={"unload_models": True, "free_memory": True},
            timeout_sec=timeout_sec,
        )
    return None


def _template_dict(step: FrozenStep) -> dict[str, Any]:
    br = step.bound_resources
    tpl = br.get("template")
    return tpl if isinstance(tpl, dict) else {}


def _load_comfyui_template(step: FrozenStep) -> dict[str, Any]:
    br = step.bound_resources
    if isinstance(br.get("template_json"), dict):
        return copy.deepcopy(br["template_json"])
    raw_path = br.get("template_path")
    if raw_path:
        path = Path(str(raw_path))
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
    return {}


def _build_comfyui_workflow_json(
    step: FrozenStep,
    uploaded_assets: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    graph = _load_comfyui_template(step)
    tpl = _template_dict(step)

    # Apply declarative static node overrides (e.g. precision-specific weight filenames)
    # so multiple precision implementations can share one topology template without hardcoding files.
    node_overrides = tpl.get("node_overrides") or {}
    if isinstance(node_overrides, dict):
        for node_id, fields in node_overrides.items():
            nid = str(node_id)
            if nid in graph and isinstance(fields, dict):
                inputs = graph[nid].setdefault("inputs", {})
                for field_name, field_val in fields.items():
                    inputs[str(field_name)] = field_val

    param_map = tpl.get("param_node_mapping") or {}
    if isinstance(param_map, dict):
        for param_name, spec in param_map.items():
            if param_name not in step.effective_params:
                continue
            val = step.effective_params[param_name]
            if isinstance(spec, dict):
                node_id = str(spec.get("node_id") or "")
                field = str(spec.get("field") or "")
                if node_id in graph and field:
                    graph[node_id].setdefault("inputs", {})[field] = val

    input_map = tpl.get("input_node_mapping") or {}
    if isinstance(input_map, dict):
        for port_name, spec in input_map.items():
            uploaded = uploaded_assets.get(port_name)
            if not uploaded:
                continue
            remote_name = str(uploaded.get("remote_name") or "")
            subfolder = str(uploaded.get("subfolder") or "")
            ref_value = f"{subfolder}/{remote_name}" if subfolder else remote_name
            if isinstance(spec, dict):
                node_id = str(spec.get("node_id") or "")
                field = str(spec.get("field") or "image")
                if node_id in graph:
                    graph[node_id].setdefault("inputs", {})[field] = ref_value

    return graph


def _resolve_diffusers_load_args(step: FrozenStep) -> dict[str, Any]:
    br = step.bound_resources
    native = br.get("native_config") if isinstance(br.get("native_config"), dict) else {}
    model_path = br.get("model_path") or ""
    config_dir = br.get("config_dir")
    pipeline_cls = native.get("pipeline_cls") or "DiffusionPipeline"

    init_options = dict(step.init_options)
    if native.get("scheduler_cls") and "scheduler_cls" not in init_options:
        init_options["scheduler_cls"] = native["scheduler_cls"]
    if native.get("scheduler_config") and "scheduler_config" not in init_options:
        init_options["scheduler_config"] = native["scheduler_config"]

    args: dict[str, Any] = {
        "model_path": str(model_path),
        "pipeline_cls": str(pipeline_cls),
        "instance_fingerprint": step.instance_fingerprint,
        "init_options": init_options,
    }
    if config_dir:
        args["config_dir"] = str(config_dir)
    return args


def _resolve_diffusers_generate_args(active: ActiveStepProgress) -> dict[str, Any]:
    step = active.frozen_step
    non_request_keys = set(step.launch_args.keys()) | set(step.init_options.keys())
    aliases = dict(step.param_aliases or {})
    request_params: dict[str, Any] = {}
    for k, v in step.effective_params.items():
        if k in non_request_keys:
            continue
        target_key = aliases.get(k, k)
        if target_key != k and target_key in step.effective_params:
            continue
        request_params[target_key] = v
    if step.seed is not None and "seed" not in request_params:
        request_params["seed"] = int(step.seed)

    for port_name, local_path in active.resolved_input_paths.items():
        if port_name == "image":
            request_params["image_path"] = local_path
        else:
            request_params[f"{port_name}_path"] = local_path

    output_port = next(iter(step.output_specs.keys()), "image")
    args: dict[str, Any] = {
        "instance_fingerprint": step.instance_fingerprint,
        "request_params": request_params,
        "output_dir": active.output_dir,
        "output_port": output_port,
    }
    if step.output_delivery:
        args["output_delivery"] = dict(step.output_delivery)
    if active.resolved_input_handles:
        args["input_handles"] = dict(active.resolved_input_handles)
    return args


def _resolve_comfyui_output_mapping(step: FrozenStep) -> dict[str, Any]:
    tpl = _template_dict(step)
    mapping = tpl.get("output_node_mapping")
    if isinstance(mapping, dict) and mapping:
        return dict(mapping)
    derived: dict[str, Any] = {}
    for port, spec in step.output_specs.items():
        if isinstance(spec, dict) and spec.get("node_id"):
            derived[port] = {"node_id": str(spec["node_id"])}
    return derived


def _released_worker_ids(history: list[StepToolEvent]) -> set[str]:
    return {
        ev.worker_id
        for ev in history
        if ev.tool in _RELEASE_TOOLS and ev.worker_id
    }


def _checked_ready_worker_ids(history: list[StepToolEvent]) -> set[str]:
    return {
        ev.worker_id
        for ev in history
        if ev.tool == "comfyui_check_ready"
        and ev.status == ToolStatus.OK
        and isinstance(ev.result, dict)
        and ev.result.get("ready") is True
        and ev.worker_id
    }


def _uploaded_assets_by_port(
    active: ActiveStepProgress,
    worker_id: str,
) -> dict[str, dict[str, Any]]:
    path_to_ports: dict[str, list[str]] = {}
    for port, path in active.resolved_input_paths.items():
        path_to_ports.setdefault(path, []).append(port)

    uploaded: dict[str, dict[str, Any]] = {}
    for ev in active.tool_history:
        if (
            ev.tool == "comfyui_upload_asset"
            and ev.status == ToolStatus.OK
            and ev.worker_id == worker_id
            and isinstance(ev.result, dict)
        ):
            local_path = str(ev.args.get("local_path") or "")
            for port in path_to_ports.get(local_path, ()):
                uploaded[port] = dict(ev.result)
    return uploaded


def _latest_event(history: list[StepToolEvent], tool_name: str) -> StepToolEvent | None:
    for ev in reversed(history):
        if ev.tool == tool_name:
            return ev
    return None


class StaticSchedulingPolicy:
    """Demo deterministic static rule hub implementing SchedulingPolicy."""

    def __init__(self) -> None:
        self._idle_released_workers: set[str] = set()
        self._pending_uncertain_error: dict[tuple[str, str], ErrorPayload] = {}

    def decide(self, ctx: SchedulingContext) -> SchedulingDecision:
        if ctx.active_step is not None or ctx.snapshot.queue_snapshot.ready_steps:
            self._idle_released_workers.clear()

        # 1. Concurrent control tools for cancelling steps always take precedence.
        cancel_decision = self._decide_cancellation(ctx)
        if cancel_decision is not None:
            return cancel_decision

        # 2. Never dispatch GPU work while the device is frozen by an unknown run.
        if ctx.snapshot.queue_snapshot.device_frozen:
            return SchedulingDecision(
                kind=DecisionKind.NOOP,
                reason=f"device frozen by run {ctx.snapshot.queue_snapshot.frozen_by_run_id}",
            )

        # 3. Single-GPU enforcement: wait for any in-flight non-control GPU tool to settle.
        if ctx.in_flight_tool is not None:
            return SchedulingDecision(
                kind=DecisionKind.NOOP,
                reason=f"waiting for in-flight tool {ctx.in_flight_tool.tool}",
            )

        # 4. Continue stepping the currently active step through its tool sequence.
        if ctx.active_step is not None:
            return self._decide_active_step(ctx, ctx.active_step)

        # 5. If GPU token is free, pick next ready step in FIFO order.
        if not ctx.gpu_token_held and ctx.snapshot.queue_snapshot.ready_steps:
            return self._decide_next_ready_step(ctx)

        # 6. Idle timeout cleanup on periodic check.
        if (
            ctx.event == WakeupEvent.PERIODIC_CHECK
            and not ctx.gpu_token_held
            and not ctx.snapshot.queue_snapshot.ready_steps
            and not ctx.snapshot.queue_snapshot.running_steps
        ):
            return self._decide_idle_cleanup(ctx)

        return SchedulingDecision(kind=DecisionKind.NOOP, reason="nothing to schedule")

    def _decide_cancellation(self, ctx: SchedulingContext) -> SchedulingDecision | None:
        if not ctx.cancelling_steps:
            return None

        alive_by_id = {w.worker_id: w for w in ctx.snapshot.hardware_snapshot.alive_workers}
        in_flight_ctrl_targets = {(c.run_id, c.step_id) for c in ctx.in_flight_control_tools}

        for st in ctx.cancelling_steps:
            if (st.run_id, st.step_id) in in_flight_ctrl_targets:
                continue
            worker = alive_by_id.get(st.worker_id) if st.worker_id else None
            if worker is None:
                continue

            cancel_events = [e for e in st.control_history if e.tool in _CANCEL_TOOLS]
            term_events = [e for e in st.control_history if e.tool == "worker_terminate"]
            cancel_sent = bool(cancel_events)
            cancel_escalated = bool(term_events)

            if cancel_sent and not cancel_escalated:
                last_cancel = cancel_events[-1]
                should_escalate = False
                if last_cancel.status == ToolStatus.ERROR:
                    should_escalate = True
                elif isinstance(last_cancel.result, dict):
                    if last_cancel.tool == "diffusers_cancel" and (
                        not last_cancel.result.get("accepted")
                        or not last_cancel.result.get("cooperative")
                    ):
                        should_escalate = True
                    if last_cancel.tool == "comfyui_interrupt" and not last_cancel.result.get("stopped"):
                        should_escalate = True
                if ctx.event == WakeupEvent.PERIODIC_CHECK:
                    should_escalate = True

                if should_escalate:
                    return SchedulingDecision(
                        kind=DecisionKind.TOOL_CALL,
                        reason=f"escalating cancellation for {st.step_id} to worker_terminate",
                        tool_call=ToolCall(
                            tool="worker_terminate",
                            worker_id=st.worker_id,
                            run_id=st.run_id,
                            step_id=st.step_id,
                            args={"grace_sec": 3.0},
                            timeout_sec=15.0,
                        ),
                    )
                continue

            if not cancel_sent and not cancel_escalated:
                backend = st.frozen_step.backend_id
                if backend == "diffusers" and st.active_call_id:
                    return SchedulingDecision(
                        kind=DecisionKind.TOOL_CALL,
                        reason=f"sending cooperative diffusers_cancel for {st.step_id}",
                        tool_call=ToolCall(
                            tool="diffusers_cancel",
                            worker_id=st.worker_id,
                            run_id=st.run_id,
                            step_id=st.step_id,
                            args={"call_id": st.active_call_id},
                            timeout_sec=10.0,
                        ),
                    )
                if backend == "comfyui" and st.external_job_id:
                    return SchedulingDecision(
                        kind=DecisionKind.TOOL_CALL,
                        reason=f"sending comfyui_interrupt for {st.step_id}",
                        tool_call=ToolCall(
                            tool="comfyui_interrupt",
                            worker_id=st.worker_id,
                            run_id=st.run_id,
                            step_id=st.step_id,
                            args={"prompt_id": st.external_job_id},
                            timeout_sec=15.0,
                        ),
                    )
                return SchedulingDecision(
                    kind=DecisionKind.TOOL_CALL,
                    reason=f"terminating worker {st.worker_id} for cancelling step {st.step_id}",
                    tool_call=ToolCall(
                        tool="worker_terminate",
                        worker_id=st.worker_id,
                        run_id=st.run_id,
                        step_id=st.step_id,
                        args={"grace_sec": 3.0},
                        timeout_sec=15.0,
                    ),
                )
        return None

    def _decide_next_ready_step(self, ctx: SchedulingContext) -> SchedulingDecision:
        ready = ctx.snapshot.queue_snapshot.ready_steps
        if not ready:
            return SchedulingDecision(kind=DecisionKind.NOOP, reason="no ready steps")

        # Short-circuit any cache-hit step immediately (zero GPU needed; never blocked behind head-of-line VRAM waits).
        for item in ready:
            if _step_key(item.run_id, item.step_id) in ctx.cache_hit_step_keys:
                return SchedulingDecision(
                    kind=DecisionKind.SELECT_STEP,
                    reason=f"selecting cache-hit step {item.run_id}/{item.step_id}",
                    selected_run_id=item.run_id,
                    selected_step_id=item.step_id,
                )

        # Next priority: keep active colocate:in_process groups flowing continuously on their bound worker.
        if ctx.inproc_priority_step_keys:
            prio_set = set(ctx.inproc_priority_step_keys)
            for item in ready:
                if _step_key(item.run_id, item.step_id) in prio_set:
                    return SchedulingDecision(
                        kind=DecisionKind.SELECT_STEP,
                        reason=f"continuing active in_process colocate group step {item.run_id}/{item.step_id}",
                        selected_run_id=item.run_id,
                        selected_step_id=item.step_id,
                    )

        first = ready[0]
        key = _step_key(first.run_id, first.step_id)

        frozen = ctx.ready_frozen_steps.get(key)
        hw = ctx.snapshot.hardware_snapshot
        alive = hw.alive_workers

        req_vram = _required_vram_mib(frozen)
        # Any other worker, mismatched loaded model, or resident ComfyUI worker (which lazy-holds VRAM
        # even when loaded_fingerprint is None) can be reclaimed via release/free/terminate.
        can_reclaim_managed = any(
            w.worker_config_hash != first.worker_config_hash
            or w.backend_id == "comfyui"
            or (w.loaded_fingerprint is not None and w.loaded_fingerprint != first.instance_fingerprint)
            for w in alive
        )
        if (
            req_vram is not None
            and hw.vram_free_mib is not None
            and hw.vram_free_mib < req_vram
            and not can_reclaim_managed
        ):
            already_hot = any(
                w.worker_config_hash == first.worker_config_hash
                and w.loaded_fingerprint == first.instance_fingerprint
                for w in alive
            )
            if not already_hot:
                return SchedulingDecision(
                    kind=DecisionKind.NOOP,
                    reason=(
                        f"free VRAM {hw.vram_free_mib} MiB < required {req_vram} MiB "
                        f"for {first.step_id}; waiting for periodic probe"
                    ),
                )

        # Do not block dispatch on conservative host_ram_mib estimates when no managed worker
        # can be reclaimed; total physical host RAM was validated at plan time and the OS
        # handles mmap/pagefile backing for cold model loads.

        return SchedulingDecision(
            kind=DecisionKind.SELECT_STEP,
            reason=f"FIFO selecting ready step {first.run_id}/{first.step_id}",
            selected_run_id=first.run_id,
            selected_step_id=first.step_id,
        )

    def _decide_active_step(
        self,
        ctx: SchedulingContext,
        active: ActiveStepProgress,
    ) -> SchedulingDecision:
        step = active.frozen_step
        last = ctx.last_tool_result
        step_pair = (active.run_id, active.step_id)

        # Step A: Interpret feedback from the last tool call if relevant to this active step.
        if last is not None and ctx.event in {WakeupEvent.TOOL_SUCCEEDED, WakeupEvent.TOOL_FAILED}:
            feedback = self._interpret_last_result(ctx, active, last)
            if feedback is not None:
                return feedback

        # If we were waiting for a Diffusers worker_terminate after an uncertain failure, settle it now.
        if step_pair in self._pending_uncertain_error:
            orig_err = self._pending_uncertain_error.pop(step_pair)
            last_term = _latest_event(active.tool_history, "worker_terminate")
            if last_term and last_term.status == ToolStatus.OK and bool((last_term.result or {}).get("terminated")):
                return SchedulingDecision(
                    kind=DecisionKind.FAIL_STEP,
                    reason="worker terminated cleanly after uncertain Diffusers error",
                    error=orig_err,
                )
            return SchedulingDecision(
                kind=DecisionKind.MARK_UNKNOWN,
                reason="failed to confirm worker termination after uncertain execution error",
                error=ErrorPayload(
                    code=ErrorCode.UNKNOWN_STATE,
                    step_id=step.step_id,
                    message=f"Could not confirm worker stop after uncertain error: {orig_err.message}",
                    retryable=False,
                ),
            )

        # Step B: Ensure GPU headroom BEFORE submitting inference.
        # Once a ComfyUI prompt has been submitted, never free/terminate/restart the bound worker due to
        # cold-start VRAM estimates (which would lose outputs or trigger duplicate execution).
        hw = ctx.snapshot.hardware_snapshot
        alive = hw.alive_workers
        protected_wids = set(ctx.protected_worker_ids)
        if active.bound_worker_id:
            matched_worker = next((w for w in alive if w.worker_id == active.bound_worker_id), None)
            if matched_worker is None:
                return SchedulingDecision(
                    kind=DecisionKind.FAIL_STEP,
                    reason=f"bound in_process worker {active.bound_worker_id} exited before step {step.step_id} ran",
                    error=ErrorPayload(
                        code=ErrorCode.BACKEND_FAILED,
                        step_id=step.step_id,
                        message=(
                            f"In-process handoff worker {active.bound_worker_id!r} is no longer alive; "
                            "volatile upstream handles are lost."
                        ),
                        hint="Resubmit the workflow or colocate group to regenerate upstream handles.",
                        retryable=False,
                    ),
                )
            other_workers = [w for w in alive if w.worker_id != matched_worker.worker_id]
        else:
            matched_worker = next(
                (w for w in alive if w.worker_config_hash == step.worker_config_hash),
                None,
            )
            other_workers = [w for w in alive if w.worker_config_hash != step.worker_config_hash]
        released_ids = _released_worker_ids(active.tool_history)
        req_vram = _required_vram_mib(step)

        submit_ev = _latest_event(active.tool_history, "comfyui_submit_prompt")
        comfy_submitted = (
            step.backend_id == "comfyui"
            and submit_ev is not None
            and submit_ev.status == ToolStatus.OK
            and bool(submit_ev.worker_id)
        )
        if comfy_submitted:
            bound_worker = next((w for w in alive if w.worker_id == submit_ev.worker_id), None)
            if bound_worker is None:
                return SchedulingDecision(
                    kind=DecisionKind.MARK_UNKNOWN,
                    reason=f"ComfyUI worker {submit_ev.worker_id} disappeared after prompt submission",
                    error=ErrorPayload(
                        code=ErrorCode.UNKNOWN_STATE,
                        step_id=step.step_id,
                        message=(
                            f"ComfyUI worker {submit_ev.worker_id} is no longer alive after submitting "
                            f"prompt {active.external_job_id}; refusing to resubmit automatically."
                        ),
                        hint="Reconcile this run via `cast reconcile <run_id> --action mark-failed`.",
                        retryable=False,
                        details={"prompt_id": active.external_job_id, "worker_id": submit_ev.worker_id},
                    ),
                )
            return self._decide_comfyui(active, bound_worker)

        for old in other_workers:
            if old.worker_id not in released_ids:
                rel_call = _release_tool_for_worker(
                    old,
                    run_id=active.run_id,
                    step_id=active.step_id,
                    timeout_sec=_bounded_timeout(active, 30.0),
                )
                if rel_call is not None:
                    return SchedulingDecision(
                        kind=DecisionKind.TOOL_CALL,
                        reason=f"releasing old worker {old.worker_id} before switching to {step.backend_id}",
                        tool_call=rel_call,
                    )
            vram_insufficient = (
                req_vram is not None
                and hw.vram_free_mib is not None
                and hw.vram_free_mib < req_vram
            )
            no_release_tool = _release_tool_for_worker(old) is None
            if (vram_insufficient or no_release_tool) and old.worker_id not in protected_wids:
                return SchedulingDecision(
                    kind=DecisionKind.TOOL_CALL,
                    reason=(
                        f"terminating old worker {old.worker_id} after release because "
                        f"free VRAM ({hw.vram_free_mib} MiB) < required ({req_vram} MiB)"
                    ),
                    tool_call=ToolCall(
                        tool="worker_terminate",
                        worker_id=old.worker_id,
                        run_id=active.run_id,
                        step_id=active.step_id,
                        args={"grace_sec": 3.0},
                        timeout_sec=_bounded_timeout(active, 15.0),
                    ),
                )

        # Same-config resident ComfyUI worker can still hold VRAM from a prior graph; reclaim it BEFORE submit.
        if (
            matched_worker is not None
            and matched_worker.backend_id == "comfyui"
            and req_vram is not None
            and hw.vram_free_mib is not None
            and hw.vram_free_mib < req_vram
        ):
            if matched_worker.worker_id not in released_ids:
                rel_call = _release_tool_for_worker(
                    matched_worker,
                    run_id=active.run_id,
                    step_id=active.step_id,
                    timeout_sec=_bounded_timeout(active, 30.0),
                )
                if rel_call is not None:
                    return SchedulingDecision(
                        kind=DecisionKind.TOOL_CALL,
                        reason=(
                            f"freeing resident ComfyUI worker {matched_worker.worker_id} because "
                            f"free VRAM ({hw.vram_free_mib} MiB) < required ({req_vram} MiB)"
                        ),
                        tool_call=rel_call,
                    )
            return SchedulingDecision(
                kind=DecisionKind.TOOL_CALL,
                reason=(
                    f"terminating resident ComfyUI worker {matched_worker.worker_id} after /free "
                    f"because free VRAM ({hw.vram_free_mib} MiB) < required ({req_vram} MiB)"
                ),
                tool_call=ToolCall(
                    tool="worker_terminate",
                    worker_id=matched_worker.worker_id,
                    run_id=active.run_id,
                    step_id=active.step_id,
                    args={"grace_sec": 3.0},
                    timeout_sec=_bounded_timeout(active, 15.0),
                ),
            )

        # Step C: Start a matching worker if none is alive.
        if matched_worker is None:
            return SchedulingDecision(
                kind=DecisionKind.TOOL_CALL,
                reason=f"starting {step.backend_id} worker for env {step.env_profile_id}",
                tool_call=ToolCall(
                    tool="worker_start",
                    worker_id=None,
                    run_id=active.run_id,
                    step_id=active.step_id,
                    args={
                        "backend_id": step.backend_id,
                        "env_profile_id": step.env_profile_id,
                        "device_id": ctx.target_device,
                        "worker_config_hash": step.worker_config_hash,
                        "launch_args": dict(step.launch_args),
                    },
                    timeout_sec=_bounded_timeout(active, 180.0),
                ),
            )

        # Step D: Dispatch next backend-native atomic tool.
        if step.backend_id == "diffusers":
            return self._decide_diffusers(active, matched_worker)
        if step.backend_id == "comfyui":
            return self._decide_comfyui(active, matched_worker)

        return SchedulingDecision(
            kind=DecisionKind.FAIL_STEP,
            reason=f"unsupported backend {step.backend_id!r} in StaticSchedulingPolicy",
            error=ErrorPayload(
                code=ErrorCode.BACKEND_FAILED,
                step_id=step.step_id,
                message=f"StaticSchedulingPolicy does not support backend {step.backend_id!r}.",
                retryable=False,
            ),
        )

    def _interpret_last_result(
        self,
        ctx: SchedulingContext,
        active: ActiveStepProgress,
        last: ToolResult,
    ) -> SchedulingDecision | None:
        step = active.frozen_step
        step_pair = (active.run_id, active.step_id)

        if last.status == ToolStatus.ERROR:
            # If releasing an old worker failed, escalate to terminating that old worker instead of failing this step.
            if last.tool in _RELEASE_TOOLS and last.worker_id:
                alive_ids = {w.worker_id for w in ctx.snapshot.hardware_snapshot.alive_workers}
                if last.worker_id in alive_ids:
                    return SchedulingDecision(
                        kind=DecisionKind.TOOL_CALL,
                        reason=f"release failed on {last.worker_id}; terminating worker to reclaim VRAM",
                        tool_call=ToolCall(
                            tool="worker_terminate",
                            worker_id=last.worker_id,
                            run_id=active.run_id,
                            step_id=active.step_id,
                            args={"grace_sec": 3.0},
                            timeout_sec=_bounded_timeout(active, 15.0),
                        ),
                    )

            err = last.error or ErrorPayload(
                code=ErrorCode.BACKEND_FAILED,
                step_id=step.step_id,
                message=f"Tool {last.tool!r} failed without error payload.",
                retryable=True,
            )
            if err.step_id is None:
                err = err.model_copy(update={"step_id": step.step_id})

            # Handle uncertain execution outcomes strictly (timeout / lost connection).
            if bool((err.details or {}).get("execution_uncertain")):
                if step.backend_id == "comfyui":
                    return SchedulingDecision(
                        kind=DecisionKind.MARK_UNKNOWN,
                        reason=f"ComfyUI tool {last.tool} ended with uncertain execution state",
                        error=ErrorPayload(
                            code=ErrorCode.UNKNOWN_STATE,
                            step_id=step.step_id,
                            message=f"External ComfyUI execution outcome uncertain after {last.tool}: {err.message}",
                            hint="Reconcile this run via `cast reconcile <run_id> --action probe|mark-failed`.",
                            retryable=False,
                            details=dict(err.details),
                        ),
                    )
                if step.backend_id == "diffusers":
                    target_wid = last.worker_id or active.worker_id
                    alive_ids = {w.worker_id for w in ctx.snapshot.hardware_snapshot.alive_workers}
                    if target_wid and target_wid in alive_ids:
                        self._pending_uncertain_error[step_pair] = err
                        return SchedulingDecision(
                            kind=DecisionKind.TOOL_CALL,
                            reason=f"terminating Diffusers worker {target_wid} after uncertain error",
                            tool_call=ToolCall(
                                tool="worker_terminate",
                                worker_id=target_wid,
                                run_id=active.run_id,
                                step_id=active.step_id,
                                args={"grace_sec": 3.0},
                                timeout_sec=15.0,
                            ),
                        )
                    return SchedulingDecision(
                        kind=DecisionKind.MARK_UNKNOWN,
                        reason="Diffusers execution uncertain and worker state could not be confirmed",
                        error=ErrorPayload(
                            code=ErrorCode.UNKNOWN_STATE,
                            step_id=step.step_id,
                            message=f"Diffusers execution uncertain: {err.message}",
                            retryable=False,
                            details=dict(err.details),
                        ),
                    )

            # If worker_terminate itself failed while cleaning up uncertain execution -> freeze UNKNOWN
            if last.tool == "worker_terminate" and step_pair in self._pending_uncertain_error:
                self._pending_uncertain_error.pop(step_pair, None)
                return SchedulingDecision(
                    kind=DecisionKind.MARK_UNKNOWN,
                    reason="worker_terminate failed after uncertain execution",
                    error=ErrorPayload(
                        code=ErrorCode.UNKNOWN_STATE,
                        step_id=step.step_id,
                        message=f"Failed to terminate worker after uncertain error: {err.message}",
                        retryable=False,
                    ),
                )

            return SchedulingDecision(
                kind=DecisionKind.FAIL_STEP,
                reason=f"tool {last.tool} failed: {err.message}",
                error=err,
            )

        result = last.result or {}

        if last.tool == "diffusers_generate":
            outputs = result.get("outputs") if isinstance(result.get("outputs"), dict) else {}
            inproc_handles = (
                result.get("inproc_handles") if isinstance(result.get("inproc_handles"), dict) else {}
            )
            if not outputs and not inproc_handles:
                return SchedulingDecision(
                    kind=DecisionKind.FAIL_STEP,
                    reason="diffusers_generate returned no outputs or in-process handles",
                    error=ErrorPayload(
                        code=ErrorCode.INVALID_OUTPUT,
                        step_id=step.step_id,
                        message="diffusers_generate returned empty outputs and inproc_handles.",
                        retryable=True,
                    ),
                )
            return SchedulingDecision(
                kind=DecisionKind.COMPLETE_STEP,
                reason="diffusers_generate succeeded",
                candidate_outputs={str(k): str(v) for k, v in outputs.items()},
                candidate_inproc_handles={str(k): dict(v) for k, v in inproc_handles.items() if isinstance(v, dict)},
            )

        if last.tool == "comfyui_check_ready":
            if not result.get("ready", False):
                return SchedulingDecision(
                    kind=DecisionKind.FAIL_STEP,
                    reason="comfyui_check_ready reported missing nodes or models",
                    error=ErrorPayload(
                        code=ErrorCode.MISSING_RESOURCE,
                        step_id=step.step_id,
                        message="ComfyUI readiness check failed due to missing nodes or models.",
                        hint="Verify isolated ComfyUI environment plugins and shared weights.",
                        retryable=True,
                        details={
                            "missing_nodes": result.get("missing_nodes") or [],
                            "missing_models": result.get("missing_models") or {},
                        },
                    ),
                )

        if last.tool == "comfyui_await_prompt":
            ext_status = str(result.get("external_status") or "").lower()
            if ext_status == "not_found":
                return SchedulingDecision(
                    kind=DecisionKind.MARK_UNKNOWN,
                    reason=f"ComfyUI prompt {active.external_job_id} returned external_status='not_found'",
                    error=ErrorPayload(
                        code=ErrorCode.UNKNOWN_STATE,
                        step_id=step.step_id,
                        message=f"ComfyUI prompt {active.external_job_id} was not found in queue or history.",
                        hint="Reconcile this run via `cast reconcile <run_id> --action probe|mark-failed`.",
                        retryable=False,
                        details={"external_status": "not_found", "prompt_id": active.external_job_id},
                    ),
                )
            if ext_status != "succeeded":
                return SchedulingDecision(
                    kind=DecisionKind.FAIL_STEP,
                    reason=f"comfyui prompt ended with external_status={ext_status!r}",
                    error=ErrorPayload(
                        code=ErrorCode.BACKEND_FAILED,
                        step_id=step.step_id,
                        message=f"ComfyUI prompt {active.external_job_id} finished with status {ext_status!r}.",
                        retryable=True,
                        details={
                            "external_status": ext_status,
                            "error_details": result.get("error_details") or {},
                        },
                    ),
                )

        if last.tool == "comfyui_fetch_outputs":
            outputs = result.get("outputs")
            if not isinstance(outputs, dict) or not outputs:
                return SchedulingDecision(
                    kind=DecisionKind.FAIL_STEP,
                    reason="comfyui_fetch_outputs returned no outputs",
                    error=ErrorPayload(
                        code=ErrorCode.INVALID_OUTPUT,
                        step_id=step.step_id,
                        message="comfyui_fetch_outputs returned an empty outputs map.",
                        retryable=True,
                    ),
                )
            return SchedulingDecision(
                kind=DecisionKind.COMPLETE_STEP,
                reason="comfyui_fetch_outputs succeeded",
                candidate_outputs={str(k): str(v) for k, v in outputs.items()},
            )

        return None

    def _decide_diffusers(
        self,
        active: ActiveStepProgress,
        worker: AliveWorkerInfo,
    ) -> SchedulingDecision:
        step = active.frozen_step

        if worker.loaded_fingerprint == step.instance_fingerprint:
            return SchedulingDecision(
                kind=DecisionKind.TOOL_CALL,
                reason=f"hot-reusing loaded diffusers pipeline {step.instance_fingerprint[:12]}",
                tool_call=ToolCall(
                    tool="diffusers_generate",
                    worker_id=worker.worker_id,
                    run_id=active.run_id,
                    step_id=active.step_id,
                    args=_resolve_diffusers_generate_args(active),
                    timeout_sec=_bounded_timeout(active, 1800.0),
                ),
            )

        if worker.loaded_fingerprint is not None:
            return SchedulingDecision(
                kind=DecisionKind.TOOL_CALL,
                reason=f"releasing mismatched pipeline on worker {worker.worker_id}",
                tool_call=ToolCall(
                    tool="diffusers_release",
                    worker_id=worker.worker_id,
                    run_id=active.run_id,
                    step_id=active.step_id,
                    args={},
                    timeout_sec=_bounded_timeout(active, 30.0),
                ),
            )

        return SchedulingDecision(
            kind=DecisionKind.TOOL_CALL,
            reason=f"loading diffusers pipeline {step.model_id} onto worker {worker.worker_id}",
            tool_call=ToolCall(
                tool="diffusers_load",
                worker_id=worker.worker_id,
                run_id=active.run_id,
                step_id=active.step_id,
                args=_resolve_diffusers_load_args(step),
                timeout_sec=_bounded_timeout(active, 600.0),
            ),
        )

    def _decide_comfyui(
        self,
        active: ActiveStepProgress,
        worker: AliveWorkerInfo,
    ) -> SchedulingDecision:
        step = active.frozen_step
        br = step.bound_resources
        tpl = _template_dict(step)

        # 1. Check required nodes & models once per worker.
        if worker.worker_id not in _checked_ready_worker_ids(active.tool_history):
            return SchedulingDecision(
                kind=DecisionKind.TOOL_CALL,
                reason=f"probing ComfyUI worker {worker.worker_id} readiness",
                tool_call=ToolCall(
                    tool="comfyui_check_ready",
                    worker_id=worker.worker_id,
                    run_id=active.run_id,
                    step_id=active.step_id,
                    args={
                        "required_nodes": list(tpl.get("required_nodes") or []),
                        "required_models": dict(tpl.get("required_models") or {}),
                    },
                    timeout_sec=_bounded_timeout(active, 30.0),
                ),
            )

        # 2. Upload local input artifacts not yet uploaded to this worker.
        uploaded = _uploaded_assets_by_port(active, worker.worker_id)
        for port_name in sorted(active.resolved_input_paths.keys()):
            if port_name not in uploaded:
                return SchedulingDecision(
                    kind=DecisionKind.TOOL_CALL,
                    reason=f"uploading input port {port_name!r} to ComfyUI worker {worker.worker_id}",
                    tool_call=ToolCall(
                        tool="comfyui_upload_asset",
                        worker_id=worker.worker_id,
                        run_id=active.run_id,
                        step_id=active.step_id,
                        args={
                            "local_path": active.resolved_input_paths[port_name],
                            "asset_type": "image",
                            "overwrite": True,
                        },
                        timeout_sec=_bounded_timeout(active, 60.0),
                    ),
                )

        # 3. Submit locked prompt graph if not yet submitted to this worker.
        submit_ev = _latest_event(active.tool_history, "comfyui_submit_prompt")
        if submit_ev is None or submit_ev.status != ToolStatus.OK or submit_ev.worker_id != worker.worker_id:
            prompt_id = active.external_job_id or str(uuid.uuid4()).lower()
            client_id = active.client_id or new_id("cli")
            workflow_api_json = _build_comfyui_workflow_json(step, uploaded)
            return SchedulingDecision(
                kind=DecisionKind.TOOL_CALL,
                reason=f"submitting ComfyUI prompt {prompt_id}",
                tool_call=ToolCall(
                    tool="comfyui_submit_prompt",
                    worker_id=worker.worker_id,
                    run_id=active.run_id,
                    step_id=active.step_id,
                    args={
                        "prompt_id": prompt_id,
                        "workflow_api_json": workflow_api_json,
                        "client_id": client_id,
                    },
                    timeout_sec=_bounded_timeout(active, 30.0),
                ),
            )

        # 4. Await prompt completion using the authoritative prompt_id synced from submit.
        await_ev = _latest_event(active.tool_history, "comfyui_await_prompt")
        if await_ev is None or await_ev.status != ToolStatus.OK or await_ev.worker_id != worker.worker_id:
            auth_prompt_id = (
                active.external_job_id
                or str((submit_ev.result or {}).get("external_job_id") or (submit_ev.result or {}).get("prompt_id") or "")
            )
            client_id = active.client_id or str(submit_ev.args.get("client_id") or new_id("cli"))
            return SchedulingDecision(
                kind=DecisionKind.TOOL_CALL,
                reason=f"awaiting ComfyUI prompt {auth_prompt_id}",
                tool_call=ToolCall(
                    tool="comfyui_await_prompt",
                    worker_id=worker.worker_id,
                    run_id=active.run_id,
                    step_id=active.step_id,
                    args={
                        "prompt_id": auth_prompt_id,
                        "client_id": client_id,
                    },
                    timeout_sec=_bounded_timeout(active, 1800.0),
                ),
            )

        # 5. Fetch generated outputs into temp output_dir.
        output_refs = (await_ev.result or {}).get("output_refs") or {}
        port_mapping = _resolve_comfyui_output_mapping(step)
        return SchedulingDecision(
            kind=DecisionKind.TOOL_CALL,
            reason=f"fetching outputs for ComfyUI prompt {active.external_job_id}",
            tool_call=ToolCall(
                tool="comfyui_fetch_outputs",
                worker_id=worker.worker_id,
                run_id=active.run_id,
                step_id=active.step_id,
                args={
                    "output_refs": dict(output_refs),
                    "port_mapping": port_mapping,
                    "output_dir": active.output_dir,
                },
                timeout_sec=_bounded_timeout(active, 120.0),
            ),
        )

    def _decide_idle_cleanup(self, ctx: SchedulingContext) -> SchedulingDecision:
        if ctx.idle_timeout_sec <= 0 or ctx.idle_sec < ctx.idle_timeout_sec:
            return SchedulingDecision(kind=DecisionKind.NOOP, reason="queue idle within timeout")

        protected_wids = set(ctx.protected_worker_ids)
        idle_workers = [
            w
            for w in ctx.snapshot.hardware_snapshot.alive_workers
            if w.state == "idle" and w.worker_id not in protected_wids
        ]
        if not idle_workers:
            return SchedulingDecision(kind=DecisionKind.NOOP, reason="no idle workers to reclaim")

        target = idle_workers[0]
        if target.worker_id not in self._idle_released_workers and (
            target.loaded_fingerprint is not None or target.backend_id == "comfyui"
        ):
            rel_call = _release_tool_for_worker(target)
            if rel_call is not None:
                self._idle_released_workers.add(target.worker_id)
                return SchedulingDecision(
                    kind=DecisionKind.TOOL_CALL,
                    reason=f"idle timeout ({ctx.idle_sec:.0f}s); releasing VRAM on worker {target.worker_id}",
                    tool_call=rel_call,
                )

        self._idle_released_workers.discard(target.worker_id)
        return SchedulingDecision(
            kind=DecisionKind.TOOL_CALL,
            reason=f"idle timeout ({ctx.idle_sec:.0f}s); terminating idle worker {target.worker_id}",
            tool_call=ToolCall(
                tool="worker_terminate",
                worker_id=target.worker_id,
                args={"grace_sec": 3.0},
                timeout_sec=15.0,
            ),
        )
