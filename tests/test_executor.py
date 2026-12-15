"""Comprehensive deterministic tests for ExecutorEngine, Verifier, and SchedulingPolicy decoupling.

Uses lightweight in-process mock adapters (no GPU or real weights required) so the entire
state machine, caching, pulling gate, failure propagation, cancel race, unknown/reconcile,
retry, and custom SchedulingPolicy decoupling tests execute in seconds.
"""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.executor.engine import ExecutorEngine
from cast_runtime.executor.policy import (
    DecisionKind,
    SchedulingContext,
    SchedulingDecision,
    SchedulingPolicy,
)
from cast_runtime.executor.static_policy import StaticSchedulingPolicy
from cast_runtime.models import (
    AliveWorkerInfo,
    ArtifactKind,
    HardwareSnapshot,
    RunRecord,
    RunStatus,
    StepKind,
    StepSpec,
    StepStatus,
    ToolCall,
    ToolResult,
    ToolStatus,
    Workflow,
    new_id,
    utc_now_iso,
)
from cast_runtime.planner.planner import Planner
from cast_runtime.planner.static_policy import StaticPlanningPolicy
from cast_runtime.registry.registry import CapabilityRegistry
from cast_runtime.storage.store import StorageManager
from cast_runtime.workers.base import BackendAdapter, ManagedWorker, ProgressCallback
from cast_runtime.workers.probe import HardwareProbe
from cast_runtime.workers.process_manager import ProcessManager
from cast_runtime.workers.registry_tools import ToolDispatcher
from tests.conftest import make_test_npy, make_test_png, mark_all_resources_ready


# ---------------------------------------------------------------------------
# Lightweight Mock Infrastructure (GPU-free, deterministic, sub-second)
# ---------------------------------------------------------------------------


class _MockProcessManager(ProcessManager):
    """In-memory ProcessManager spawning mock ManagedWorkers without real subprocesses."""

    def __init__(self, config: RuntimeConfig) -> None:
        super().__init__(config)
        self.started_calls: list[dict[str, Any]] = []
        self.terminated_ids: list[str] = []
        self.fail_terminate: bool = False

    def worker_start(
        self,
        *,
        backend_id: str,
        env_profile_id: str,
        device_id: str,
        worker_config_hash: str,
        launch_args: dict[str, Any] | None = None,
        timeout_sec: float = 120.0,
    ) -> dict[str, Any]:
        wid = new_id(f"mock_{backend_id}")
        now = utc_now_iso()
        worker = ManagedWorker(
            worker_id=wid,
            backend_id=backend_id,
            env_profile_id=env_profile_id,
            device_id=device_id,
            worker_config_hash=worker_config_hash,
            pid=90000 + len(self.started_calls),
            endpoint=f"http://127.0.0.1:59999/{wid}",
            process=None,
            launch_args=dict(launch_args or {}),
            loaded_fingerprint=None,
            state="idle",
            started_at=now,
            started_mono=time.monotonic(),
            last_active_at=now,
        )
        self.register_external_worker(worker)
        self.started_calls.append({"worker_id": wid, "backend_id": backend_id})
        return {"worker_id": wid, "pid": worker.pid, "endpoint": worker.endpoint}

    def worker_probe(self, worker_id: str, timeout_sec: float = 3.0) -> dict[str, Any]:
        w = self.get_worker(worker_id)
        return {
            "alive": w.is_process_alive(),
            "healthy": w.is_process_alive(),
            "worker_config_hash": w.worker_config_hash,
            "loaded_fingerprint": w.loaded_fingerprint,
            "uptime_sec": 1.0,
        }

    def worker_terminate(self, worker_id: str, grace_sec: float = 5.0) -> dict[str, Any]:
        self.terminated_ids.append(worker_id)
        if self.fail_terminate:
            return {"terminated": False, "exit_code": None}
        with self._lock:
            w = self._workers.pop(worker_id, None)
            if w is not None:
                w.state = "stopped"
        return {"terminated": True, "exit_code": 0}


class _MockHardwareProbe(HardwareProbe):
    def __init__(
        self,
        pm: _MockProcessManager,
        *,
        device_name: str = "Mock RTX 5070 Ti",
        vram_total: int = 12288,
        vram_free: int = 10240,
        host_ram_total_mib: int = 32768,
        host_ram_available_mib: int = 24576,
    ) -> None:
        super().__init__(device_id="cuda:0", worker_provider=pm.list_alive_workers)
        self.device_name = device_name
        self.vram_total = vram_total
        self.vram_free = vram_free
        self.host_ram_total_mib = host_ram_total_mib
        self.host_ram_available_mib = host_ram_available_mib

    def sample(self, device_id: str | None = None) -> HardwareSnapshot:
        return HardwareSnapshot(
            sampled_at=utc_now_iso(),
            device_id=device_id or self.device_id,
            device_name=self.device_name,
            vram_total_mib=self.vram_total,
            vram_used_mib=max(0, self.vram_total - self.vram_free),
            vram_free_mib=self.vram_free,
            host_ram_total_mib=self.host_ram_total_mib,
            host_ram_available_mib=self.host_ram_available_mib,
            alive_workers=self._worker_provider() if self._worker_provider else [],
        )


class _MockDiffusersAdapter(BackendAdapter):
    backend_id = "diffusers"

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []
        self.generate_count = 0
        self.fail_steps: set[str] = set()
        self.uncertain_steps: set[str] = set()
        self.corrupt_steps: set[str] = set()
        self.block_event: threading.Event | None = None
        self.started_event: threading.Event | None = None
        self.late_output_on_cancel = False
        self.handles: dict[str, dict[str, Any]] = {}
        self.dropped_handles: list[str] = []

    def supported_tools(self) -> set[str]:
        return {
            "diffusers_load",
            "diffusers_generate",
            "diffusers_drop_handles",
            "diffusers_cancel",
            "diffusers_release",
        }

    def concurrent_tools(self) -> set[str]:
        return {"diffusers_cancel"}

    def execute(
        self,
        call: ToolCall,
        worker: ManagedWorker,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        self.calls.append(call)
        if call.tool == "diffusers_load":
            return {
                "loaded_fingerprint": call.args["instance_fingerprint"],
                "load_ms": 5,
                "reused": worker.loaded_fingerprint == call.args["instance_fingerprint"],
            }
        if call.tool == "diffusers_release":
            return {"released": True, "cleared_fingerprint": worker.loaded_fingerprint}
        if call.tool == "diffusers_drop_handles":
            dropped = 0
            for hid in list(call.args.get("handle_ids") or []):
                if hid in self.handles:
                    del self.handles[hid]
                    self.dropped_handles.append(hid)
                    dropped += 1
            return {"dropped_count": dropped}
        if call.tool == "diffusers_cancel":
            if self.block_event is not None and not self.late_output_on_cancel:
                self.block_event.set()
            return {"accepted": True, "cooperative": True}
        if call.tool == "diffusers_generate":
            self.generate_count += 1
            if self.started_event is not None:
                self.started_event.set()
            if self.block_event is not None:
                self.block_event.wait(timeout=5.0)
            if call.step_id in self.uncertain_steps:
                raise CastError(
                    ErrorCode.BACKEND_FAILED,
                    "Simulated generate timeout",
                    step_id=call.step_id,
                    details={"execution_uncertain": True},
                )
            if call.step_id in self.fail_steps:
                raise CastError(ErrorCode.OUT_OF_MEMORY, "Simulated OOM during generation", step_id=call.step_id)

            out_dir = Path(call.args["output_dir"])
            out_port = str(call.args.get("output_port") or "image")
            out_delivery_map = dict(call.args.get("output_delivery") or {})
            delivery = str(out_delivery_map.get(out_port) or "artifact")
            in_handles = dict(call.args.get("input_handles") or {})
            for port_name, hid in in_handles.items():
                if hid not in self.handles:
                    raise CastError(
                        ErrorCode.BACKEND_FAILED,
                        f"Missing mock in-process handle {hid!r} for port {port_name!r}",
                        step_id=call.step_id,
                    )

            req = call.args.get("request_params") or {}
            w = int(req.get("width") or 64)
            h = int(req.get("height") or 64)
            outputs: dict[str, str] = {}
            inproc_handles: dict[str, dict[str, Any]] = {}

            if delivery in ("artifact", "both"):
                out_path = out_dir / f"{out_port}.png"
                if call.step_id in self.corrupt_steps:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(b"not-a-valid-png")
                else:
                    color = ((self.generate_count * 37) % 250, 120, 200)
                    make_test_png(out_path, width=w, height=h, color=color)
                outputs[out_port] = str(out_path)

            if delivery in ("in_process", "both"):
                hid = f"hdl_mock_{self.generate_count}"
                meta = {"width": w, "height": h, "channels": 3, "color_space": "RGB"}
                self.handles[hid] = {"worker_id": worker.worker_id, "metadata": meta}
                inproc_handles[out_port] = {
                    "handle_id": hid,
                    "kind": "image",
                    "device": "cpu",
                    "metadata": meta,
                }
            return {
                "outputs": outputs,
                "inproc_handles": inproc_handles,
                "infer_ms": 10,
                "steps_completed": 2,
            }
        raise CastError(ErrorCode.INVALID_INPUT, f"Unexpected tool {call.tool}")


class _MockComfyUIAdapter(BackendAdapter):
    """Realistic ComfyUI v0.3.34 mock: ignores client prompt_id, returns server UUID,
    emits outputs ONLY for SaveImage nodes in the submitted graph, and computes accurate dimensions."""

    backend_id = "comfyui"

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []
        self.scale_override: int | None = None
        self.uploaded_paths: dict[str, Path] = {}
        self.reconcile_status: str = "running"
        self.reconcile_output_size: tuple[int, int] = (256, 256)
        self.fail_steps: set[str] = set()
        self.uncertain_submit_steps: set[str] = set()
        self.not_found_await_steps: set[str] = set()
        self.submitted_graphs: dict[str, dict[str, Any]] = {}
        self.last_client_prompt_id: str | None = None
        self.last_server_prompt_id: str | None = None
        self.last_awaited_prompt_id: str | None = None
        self.last_target_size: tuple[int, int] = (256, 256)
        self.free_calls: int = 0
        self.on_free: Any = None

    def supported_tools(self) -> set[str]:
        return {
            "comfyui_check_ready",
            "comfyui_upload_asset",
            "comfyui_submit_prompt",
            "comfyui_await_prompt",
            "comfyui_fetch_outputs",
            "comfyui_free",
            "comfyui_interrupt",
        }

    def concurrent_tools(self) -> set[str]:
        return {"comfyui_interrupt"}

    def _compute_graph_output_size(self, graph: dict[str, Any]) -> tuple[int, int]:
        has_upscale = any(
            isinstance(n, dict) and n.get("class_type") == "ImageUpscaleWithModel"
            for n in graph.values()
        )
        load_node = next(
            (n for n in graph.values() if isinstance(n, dict) and n.get("class_type") == "LoadImage"),
            None,
        )
        latent_node = next(
            (
                n
                for n in graph.values()
                if isinstance(n, dict)
                and n.get("class_type") in {"EmptyLatentImage", "EmptySD3LatentImage"}
            ),
            None,
        )
        if load_node is not None:
            img_name = str((load_node.get("inputs") or {}).get("image") or "")
            local = self.uploaded_paths.get(img_name)
            if local and local.is_file():
                from PIL import Image

                with Image.open(local) as im:
                    scale = self.scale_override if self.scale_override is not None else (2 if has_upscale else 1)
                    return im.size[0] * scale, im.size[1] * scale
        if latent_node is not None:
            inp = latent_node.get("inputs") or {}
            w = int(inp.get("width") or 512)
            h = int(inp.get("height") or 512)
            scale = self.scale_override if self.scale_override is not None else (2 if has_upscale else 1)
            return w * scale, h * scale
        return self.reconcile_output_size

    def execute(
        self,
        call: ToolCall,
        worker: ManagedWorker,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        self.calls.append(call)
        if call.tool == "comfyui_check_ready":
            return {"ready": True, "missing_nodes": [], "missing_models": {}, "system_stats": {}}
        if call.tool == "comfyui_upload_asset":
            lp = Path(call.args["local_path"])
            self.uploaded_paths[lp.name] = lp
            return {"remote_name": lp.name, "subfolder": "", "type": "input"}
        if call.tool == "comfyui_submit_prompt":
            if call.step_id in self.uncertain_submit_steps:
                raise CastError(
                    ErrorCode.BACKEND_FAILED,
                    "Simulated ComfyUI submit disconnect",
                    step_id=call.step_id,
                    details={"execution_uncertain": True},
                )
            # Mimic ComfyUI v0.3.34: ignore requested prompt_id and issue a fresh server UUID
            self.last_client_prompt_id = str(call.args["prompt_id"])
            server_pid = str(uuid.uuid4())
            self.last_server_prompt_id = server_pid
            graph = dict(call.args.get("workflow_api_json") or {})
            self.submitted_graphs[server_pid] = graph
            self.last_target_size = self._compute_graph_output_size(graph)
            return {"prompt_id": server_pid, "external_job_id": server_pid, "queue_number": 1}
        if call.tool == "comfyui_await_prompt":
            pid = str(call.args.get("prompt_id") or "")
            self.last_awaited_prompt_id = pid
            if call.step_id in self.not_found_await_steps:
                return {"external_status": "not_found", "output_refs": {}, "node_timings": {}}
            if call.step_id in self.fail_steps:
                return {"external_status": "failed", "output_refs": {}, "node_timings": {}}
            if call.args.get("client_id", "").startswith("rec_"):
                if self.reconcile_status == "succeeded":
                    self.last_target_size = self.reconcile_output_size
                    return {
                        "external_status": "succeeded",
                        "output_refs": {"9": {"images": [{"filename": "rec_out.png"}]}},
                        "node_timings": {"9": 12},
                    }
                return {"external_status": self.reconcile_status, "output_refs": {}, "node_timings": {}}
            graph = self.submitted_graphs.get(pid)
            if graph is None:
                # Server does NOT know the client-side prompt_id!
                return {"external_status": "not_found", "output_refs": {}, "node_timings": {}}
            save_nodes = [
                nid for nid, node in graph.items()
                if isinstance(node, dict) and node.get("class_type") == "SaveImage"
            ]
            output_refs = {
                nid: {"images": [{"filename": f"out_{nid}.png"}]} for nid in save_nodes
            }
            return {
                "external_status": "succeeded",
                "output_refs": output_refs,
                "node_timings": {nid: 15 for nid in save_nodes},
            }
        if call.tool == "comfyui_fetch_outputs":
            out_dir = Path(call.args["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            port_mapping = call.args["port_mapping"]
            w, h = self.last_target_size
            outputs: dict[str, str] = {}
            for port_name in port_mapping:
                p = out_dir / f"{port_name}.png"
                make_test_png(p, width=w, height=h, color=(40, 180, 90))
                outputs[port_name] = str(p)
            return {"outputs": outputs}
        if call.tool == "comfyui_free":
            self.free_calls += 1
            if callable(self.on_free):
                self.on_free()
            return {"accepted": True}
        if call.tool == "comfyui_interrupt":
            return {"deleted_from_queue": False, "interrupted": True, "stopped": True}
        raise CastError(ErrorCode.INVALID_INPUT, f"Unexpected tool {call.tool}")


def _build_mock_engine(
    config: RuntimeConfig,
    *,
    ready: bool = True,
    policy: SchedulingPolicy | None = None,
    puller: Any = None,
) -> tuple[ExecutorEngine, _MockDiffusersAdapter, _MockComfyUIAdapter, _MockProcessManager, _MockHardwareProbe]:
    config.poll_interval_sec = 0.05
    storage = StorageManager(config)
    registry = CapabilityRegistry(config)
    if ready:
        mark_all_resources_ready(config, registry)
    planner = Planner(registry, storage=storage, policy=StaticPlanningPolicy(seed_generator=lambda: 101))
    pm = _MockProcessManager(config)
    probe = _MockHardwareProbe(pm)
    diff_adapter = _MockDiffusersAdapter()
    comfy_adapter = _MockComfyUIAdapter()
    dispatcher = ToolDispatcher(
        config,
        process_manager=pm,
        adapters={"diffusers": diff_adapter, "comfyui": comfy_adapter},
        autoload=True,
    )
    engine = ExecutorEngine(
        config=config,
        storage=storage,
        registry=registry,
        planner=planner,
        dispatcher=dispatcher,
        probe=probe,
        puller=puller,
        policy=policy,
        skip_resource_verification=True,
    )
    engine.start()
    return engine, diff_adapter, comfy_adapter, pm, probe


def _wait_for_run(engine: ExecutorEngine, run_id: str, timeout: float = 5.0) -> RunRecord:
    deadline = time.monotonic() + timeout
    terminal = {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}
    while time.monotonic() < deadline:
        r = engine.get_run(run_id)
        if r.status in terminal:
            return r
        time.sleep(0.02)
    return engine.get_run(run_id)


# ---------------------------------------------------------------------------
# 1. Multi-step Cross-Backend DAG & `image_scale_matches` Verification
# ---------------------------------------------------------------------------


def test_cross_backend_dag_and_image_scale_matches_verification(isolated_config: RuntimeConfig) -> None:
    engine, diff_adapter, comfy_adapter, _pm, _probe = _build_mock_engine(isolated_config)
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "a red panda", "width": 256, "height": 256, "seed": 42},
                ),
                StepSpec(
                    step_id="sr",
                    kind=StepKind.TASK,
                    task="image-super-resolution@1",
                    model="auto",
                    backend="auto",
                    inputs={"image": {"from": "gen.image"}},
                    params={"scale": 2},
                ),
            ]
        )
        run, created = engine.submit_run(wf)
        assert created is True
        done = _wait_for_run(engine, run.run_id)
        assert done.status == RunStatus.SUCCEEDED

        by_step = {s.step_id: s for s in done.steps}
        assert by_step["gen"].status == StepStatus.SUCCEEDED
        assert by_step["sr"].status == StepStatus.SUCCEEDED
        sr_art = engine.storage.require_artifact(by_step["sr"].outputs["image"])
        assert sr_art.metadata["width"] == 512
        assert sr_art.metadata["height"] == 512

        # Now force ComfyUI mock to output 1x instead of 2x -> image_scale_matches MUST reject with INVALID_OUTPUT
        comfy_adapter.scale_override = 1
        wf_bad_scale = Workflow(
            steps=[
                StepSpec(
                    step_id="sr_bad",
                    kind=StepKind.TASK,
                    task="image-super-resolution@1",
                    inputs={"image": by_step["gen"].outputs["image"]},
                    params={"scale": 2},
                    reuse_cache=False,
                )
            ]
        )
        run2, _ = engine.submit_run(wf_bad_scale)
        done2 = _wait_for_run(engine, run2.run_id)
        assert done2.status == RunStatus.FAILED
        assert done2.steps[0].error is not None
        assert done2.steps[0].error.code == ErrorCode.INVALID_OUTPUT
        assert done2.steps[0].outputs is None  # failed output never published
    finally:
        engine.stop()


# ---------------------------------------------------------------------------
# 2. step_cache Hit, --no-cache Write-Back, and Corrupt Cache Miss Recovery
# ---------------------------------------------------------------------------


def test_step_cache_hit_no_cache_writeback_and_corrupt_cache_miss_recovery(
    isolated_config: RuntimeConfig,
) -> None:
    engine, diff_adapter, _comfy, _pm, _probe = _build_mock_engine(isolated_config)
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "cache test", "width": 256, "height": 256, "seed": 77},
                )
            ]
        )

        # Run 1: cache miss -> executes backend and populates step_cache
        r1, _ = engine.submit_run(wf)
        d1 = _wait_for_run(engine, r1.run_id)
        assert d1.status == RunStatus.SUCCEEDED
        assert d1.steps[0].cache_hit is False
        assert diff_adapter.generate_count == 1
        art1_id = d1.steps[0].outputs["image"]

        # Run 2: identical workflow -> cache hit short-circuits backend execution
        r2, _ = engine.submit_run(wf)
        d2 = _wait_for_run(engine, r2.run_id)
        assert d2.status == RunStatus.SUCCEEDED
        assert d2.steps[0].cache_hit is True
        assert d2.steps[0].outputs["image"] == art1_id
        assert diff_adapter.generate_count == 1  # NOT incremented!

        # Run 3: --no-cache (reuse_cache=False) skips lookup, recomputes, and writes back new artifact
        wf_nocache = Workflow(
            steps=[wf.steps[0].model_copy(update={"reuse_cache": False})]
        )
        r3, _ = engine.submit_run(wf_nocache)
        d3 = _wait_for_run(engine, r3.run_id)
        assert d3.status == RunStatus.SUCCEEDED
        assert d3.steps[0].cache_hit is False
        assert diff_adapter.generate_count == 2
        art3_id = d3.steps[0].outputs["image"]
        assert art3_id != art1_id

        # Run 4: cache lookup now hits the newly written-back artifact from Run 3
        r4, _ = engine.submit_run(wf)
        d4 = _wait_for_run(engine, r4.run_id)
        assert d4.status == RunStatus.SUCCEEDED
        assert d4.steps[0].cache_hit is True
        assert d4.steps[0].outputs["image"] == art3_id
        assert diff_adapter.generate_count == 2

        # Run 5: corrupt cached artifact file on disk -> treated as miss, pruned, and recomputed
        art3 = engine.storage.require_artifact(art3_id)
        art3_path = engine.storage.resolve_artifact_path(art3)
        art3_path.chmod(0o666)
        art3_path.write_bytes(b"corrupted-bytes")

        r5, _ = engine.submit_run(wf)
        d5 = _wait_for_run(engine, r5.run_id)
        assert d5.status == RunStatus.SUCCEEDED
        assert d5.steps[0].cache_hit is False
        assert diff_adapter.generate_count == 3
        assert d5.steps[0].outputs["image"] != art3_id
    finally:
        engine.stop()


# ---------------------------------------------------------------------------
# 3. Pre-queue `pulling` Gate (Success & Failure Marks Unstarted Steps Skipped)
# ---------------------------------------------------------------------------


class _FakePuller:
    def __init__(self, config: RuntimeConfig, registry: CapabilityRegistry, *, should_fail: bool = False) -> None:
        self.config = config
        self.registry = registry
        self.should_fail = should_fail
        self.called = False

    def pull_resources(self, resources: list[Any], progress_cb: Any = None) -> None:
        self.called = True
        if progress_cb:
            progress_cb("pulling stub resources", 1, 2)
        if self.should_fail:
            raise CastError(ErrorCode.MISSING_RESOURCE, "Simulated network pull failure")
        mark_all_resources_ready(self.config, self.registry)


def test_pulling_gate_failure_marks_unstarted_steps_skipped_and_blocks_retry(
    isolated_config: RuntimeConfig,
) -> None:
    storage = StorageManager(isolated_config)
    registry = CapabilityRegistry(isolated_config)
    fake_puller = _FakePuller(isolated_config, registry, should_fail=True)
    engine, _diff, _comfy, _pm, _probe = _build_mock_engine(isolated_config, ready=False, puller=fake_puller)
    try:
        wf = Workflow(
            auto_pull=True,
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "pull fail", "seed": 1},
                ),
                StepSpec(
                    step_id="sr",
                    kind=StepKind.MODEL,
                    model="realesrgan-x2plus",
                    operation="upscale",
                    inputs={"image": {"from": "gen.image"}},
                ),
            ],
        )
        run, _ = engine.submit_run(wf)
        assert run.status == RunStatus.PULLING
        done = _wait_for_run(engine, run.run_id)
        assert fake_puller.called is True
        assert done.status == RunStatus.FAILED
        assert done.error is not None and done.error.code == ErrorCode.MISSING_RESOURCE
        for st in done.steps:
            assert st.status == StepStatus.SKIPPED
            assert st.inputs is None

        # Pulling failure must NOT allow single-step retry (resubmit instead)
        with pytest.raises(CastError) as exc_info:
            engine.retry_step(done.run_id, "gen")
        assert exc_info.value.code == ErrorCode.INVALID_STATE
    finally:
        engine.stop()


def test_pulling_gate_success_transitions_to_queued_and_succeeds(
    isolated_config: RuntimeConfig,
) -> None:
    # Build engine with ready=False and a puller that marks resources ready
    engine, _diff, _comfy, _pm, _probe = _build_mock_engine(isolated_config, ready=False)
    engine.puller = _FakePuller(isolated_config, engine.registry, should_fail=False)
    try:
        wf = Workflow(
            auto_pull=True,
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "pull ok", "width": 256, "height": 256, "seed": 5},
                )
            ],
        )
        run, _ = engine.submit_run(wf)
        assert run.status == RunStatus.PULLING
        done = _wait_for_run(engine, run.run_id)
        assert done.status == RunStatus.SUCCEEDED
        assert done.steps[0].status == StepStatus.SUCCEEDED
    finally:
        engine.stop()


# ---------------------------------------------------------------------------
# 4. Failure Propagation & Single-Step Retry with parent_run_id & Upstream Check
# ---------------------------------------------------------------------------


def test_failure_propagation_and_single_step_retry_with_upstream_verification(
    isolated_config: RuntimeConfig,
) -> None:
    engine, _diff, comfy_adapter, _pm, _probe = _build_mock_engine(isolated_config)
    try:
        # Step 1 (gen) succeeds, Step 2 (sr) fails -> Step 3 (downstream sr2) & Step 4 (unstarted independent branch) become SKIPPED
        comfy_adapter.fail_steps.add("sr")
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "tree", "width": 256, "height": 256, "seed": 11},
                ),
                StepSpec(
                    step_id="sr",
                    kind=StepKind.MODEL,
                    model="realesrgan-x2plus",
                    operation="upscale",
                    inputs={"image": {"from": "gen.image"}},
                ),
                StepSpec(
                    step_id="sr2",
                    kind=StepKind.MODEL,
                    model="realesrgan-x2plus",
                    operation="upscale",
                    inputs={"image": {"from": "sr.image"}},
                ),
                StepSpec(
                    step_id="branch_indep",
                    kind=StepKind.MODEL,
                    model="realesrgan-x2plus",
                    operation="upscale",
                    inputs={"image": {"from": "gen.image"}},
                ),
            ]
        )
        run, _ = engine.submit_run(wf)
        failed = _wait_for_run(engine, run.run_id)
        assert failed.status == RunStatus.FAILED
        by_id = {s.step_id: s for s in failed.steps}
        assert by_id["gen"].status == StepStatus.SUCCEEDED
        assert by_id["sr"].status == StepStatus.FAILED
        assert by_id["sr2"].status == StepStatus.SKIPPED
        assert by_id["branch_indep"].status == StepStatus.SKIPPED
        # Upstream artifact from gen is preserved
        gen_art_id = by_id["gen"].outputs["image"]
        assert engine.storage.get_artifact(gen_art_id) is not None

        # Disallowed override keys rejected
        with pytest.raises(CastError) as exc_ov:
            engine.retry_step(failed.run_id, "sr", overrides={"inputs": {"image": "hack"}})
        assert exc_ov.value.code == ErrorCode.INVALID_INPUT

        # Now fix ComfyUI mock and retry ONLY step `sr`
        comfy_adapter.fail_steps.clear()
        retry_run = engine.retry_step(failed.run_id, "sr", overrides={"options": {"vram_mode": "lowvram"}})
        assert retry_run.parent_run_id == failed.run_id
        assert len(retry_run.steps) == 1
        assert retry_run.steps[0].step_id == "sr"
        assert retry_run.steps[0].inputs == {"image": gen_art_id}

        retry_done = _wait_for_run(engine, retry_run.run_id)
        assert retry_done.status == RunStatus.SUCCEEDED

        # If upstream artifact is removed (e.g. reclaimed by GC), retry MUST fail with MISSING_RESOURCE
        with engine.storage.db.transaction() as conn:
            conn.execute("DELETE FROM artifacts WHERE artifact_id = ?", (gen_art_id,))
        with pytest.raises(CastError) as exc_gc:
            engine.retry_step(failed.run_id, "sr")
        assert exc_gc.value.code == ErrorCode.MISSING_RESOURCE
    finally:
        engine.stop()


# ---------------------------------------------------------------------------
# 5. Cancellation Race (Late Output Discarded, Never Published/Cached, Irreversible)
# ---------------------------------------------------------------------------


def test_cancel_race_discards_late_output_and_keeps_terminal_irreversible(
    isolated_config: RuntimeConfig,
) -> None:
    engine, diff_adapter, _comfy, _pm, _probe = _build_mock_engine(isolated_config)
    try:
        diff_adapter.started_event = threading.Event()
        diff_adapter.block_event = threading.Event()
        # Simulate late-arriving normal output AFTER cancel was requested
        diff_adapter.late_output_on_cancel = True

        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "cancel me", "width": 256, "height": 256, "seed": 88},
                ),
                StepSpec(
                    step_id="sr",
                    kind=StepKind.MODEL,
                    model="realesrgan-x2plus",
                    operation="upscale",
                    inputs={"image": {"from": "gen.image"}},
                ),
            ]
        )
        run, _ = engine.submit_run(wf)
        assert diff_adapter.started_event.wait(timeout=3.0)

        # Request cancel while gen is in-flight
        cancelling_run, already = engine.cancel_run(run.run_id)
        assert already is False
        assert cancelling_run.status == RunStatus.CANCELLING

        # Unblock the mock generate so it returns a late valid image output
        diff_adapter.block_event.set()

        done = _wait_for_run(engine, run.run_id)
        assert done.status == RunStatus.CANCELLED
        by_id = {s.step_id: s for s in done.steps}
        assert by_id["gen"].status == StepStatus.CANCELLED
        assert by_id["gen"].outputs is None  # late output discarded, NEVER published!
        assert by_id["sr"].status == StepStatus.SKIPPED

        # No artifact published and no step_cache written for cancelled run
        assert engine.storage.list_artifacts() == []
        with engine.storage.db.read_only() as conn:
            cache_cnt = conn.execute("SELECT COUNT(*) FROM step_cache").fetchone()[0]
        assert cache_cnt == 0

        # Idempotent cancel on already cancelled run returns (run, True)
        again, already2 = engine.cancel_run(run.run_id)
        assert already2 is True and again.status == RunStatus.CANCELLED
    finally:
        engine.stop()


# ---------------------------------------------------------------------------
# 6. `unknown` Device Freeze + `reconcile(probe)` & `reconcile(mark_failed)`
# ---------------------------------------------------------------------------


def test_unknown_device_freeze_and_reconcile_probe_and_mark_failed(
    isolated_config: RuntimeConfig,
) -> None:
    engine, _diff, comfy_adapter, pm, _probe = _build_mock_engine(isolated_config)
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="comfyui",
                    params={"prompt": "reconcile test", "width": 256, "height": 256, "seed": 12},
                )
            ]
        )
        plan = engine.plan_workflow(wf)
        run, _ = engine.storage.create_run(
            workflow=wf, plan=plan, initial_status=RunStatus.RUNNING, request_hash=wf.normalized_hash()
        )
        # Simulate external ComfyUI job submitted on a surviving worker before crash
        step_plan = plan.steps[0]
        pm.worker_start(
            backend_id="comfyui",
            env_profile_id=step_plan.env_profile_id,
            device_id="cuda:0",
            worker_config_hash=step_plan.worker_config_hash,
        )
        engine.storage.update_step(run.run_id, "gen", status=StepStatus.RUNNING, external_job_id="11111111-1111-1111-1111-111111111111")
        engine.mark_run_unknown(run.run_id, "gen", reason="simulated crash")

        # Device is frozen -> new submissions rejected with UNKNOWN_STATE
        assert engine.get_health()["device_frozen"] is True
        with pytest.raises(CastError) as exc_frozen:
            engine.submit_run(wf)
        assert exc_frozen.value.code == ErrorCode.UNKNOWN_STATE

        # reconcile(probe) when external job is still running/unconfirmed -> stays unknown & frozen
        comfy_adapter.reconcile_status = "running"
        probe_res1 = engine.reconcile_run(run.run_id, "probe")
        assert probe_res1["reconciled"] is False
        assert probe_res1["device_frozen"] is True
        assert engine.get_run(run.run_id).status == RunStatus.UNKNOWN

        # reconcile(probe) when external job confirms succeeded -> fetches, verifies, publishes, unfreezes!
        comfy_adapter.reconcile_status = "succeeded"
        comfy_adapter.reconcile_output_size = (256, 256)
        probe_res2 = engine.reconcile_run(run.run_id, "probe")
        assert probe_res2["reconciled"] is True
        assert probe_res2["device_frozen"] is False
        assert engine.get_run(run.run_id).status == RunStatus.SUCCEEDED
        assert engine.get_run(run.run_id).steps[0].outputs is not None

        # Second scenario: unknown + reconcile(mark_failed) terminates surviving worker & unfreezes
        run2, _ = engine.storage.create_run(
            workflow=wf, plan=plan, initial_status=RunStatus.RUNNING, request_hash=wf.normalized_hash()
        )
        engine.mark_run_unknown(run2.run_id, "gen", reason="lost worker")
        assert engine.get_health()["device_frozen"] is True

        mf_res = engine.reconcile_run(run2.run_id, "mark_failed")
        assert mf_res["reconciled"] is True
        assert mf_res["device_frozen"] is False
        assert engine.get_run(run2.run_id).status == RunStatus.FAILED
        assert len(pm.terminated_ids) >= 1
    finally:
        engine.stop()


# ---------------------------------------------------------------------------
# 7. Tensor Semantic Metadata Validation on Upload
# ---------------------------------------------------------------------------


def test_tensor_upload_rejects_missing_semantic_metadata_and_accepts_valid_subtype(
    isolated_config: RuntimeConfig, tmp_path: Path
) -> None:
    engine, _diff, _comfy, _pm, _probe = _build_mock_engine(isolated_config)
    try:
        npy_path = make_test_npy(tmp_path / "feat.npy", shape=(4, 1024), dtype="float32")

        # Raw tensor upload without axes & representation MUST fail with 400 INVALID_INPUT
        with pytest.raises(CastError) as exc_info:
            engine.upload_artifact(file_path=npy_path, kind=ArtifactKind.TENSOR)
        assert exc_info.value.code == ErrorCode.INVALID_INPUT

        # Raw tensor upload WITH valid axes & representation succeeds
        rec1 = engine.upload_artifact(
            file_path=npy_path,
            kind=ArtifactKind.TENSOR,
            metadata={"axes": ["frame", "dim"], "representation": "custom-feat"},
        )
        assert rec1.metadata["shape"] == [4, 1024]
        assert rec1.metadata["dtype"] == "float32"

        # Named subtype lab-frame-embedding@1 supplies fixed axes/representation automatically
        rec2 = engine.upload_artifact(
            file_path=npy_path,
            kind=ArtifactKind.TENSOR,
            artifact_type="lab-frame-embedding@1",
        )
        assert rec2.artifact_type == "lab-frame-embedding@1"
        assert rec2.metadata["representation"] == "lab-frame-embedding-v1"

        # Named subtype rejects mismatched trailing dimension (expected [null, 1024])
        bad_npy = make_test_npy(tmp_path / "bad_feat.npy", shape=(4, 512), dtype="float32")
        with pytest.raises(CastError) as exc_bad:
            engine.upload_artifact(
                file_path=bad_npy,
                kind=ArtifactKind.TENSOR,
                artifact_type="lab-frame-embedding@1",
            )
        assert exc_bad.value.code == ErrorCode.INVALID_INPUT
    finally:
        engine.stop()


# ---------------------------------------------------------------------------
# 8. Hard Decoupling Verification #2: Custom SchedulingPolicy Injection & Safety Gates
# ---------------------------------------------------------------------------


class _ReverseOrderCustomSchedulingPolicy:
    """Custom SchedulingPolicy that picks READY steps in REVERSE (LIFO) order instead of FIFO,
    delegating per-step tool calls to StaticSchedulingPolicy once selected."""

    def __init__(self) -> None:
        self._inner = StaticSchedulingPolicy()
        self.selection_order: list[str] = []

    def decide(self, ctx: SchedulingContext) -> SchedulingDecision:
        if (
            not ctx.gpu_token_held
            and ctx.active_step is None
            and ctx.in_flight_tool is None
            and not ctx.cancelling_steps
            and not ctx.snapshot.queue_snapshot.device_frozen
            and len(ctx.snapshot.queue_snapshot.ready_steps) >= 2
        ):
            # Pick the LAST ready step (LIFO) instead of FIFO ready_steps[0]
            last_ready = ctx.snapshot.queue_snapshot.ready_steps[-1]
            self.selection_order.append(last_ready.step_id)
            return SchedulingDecision(
                kind=DecisionKind.SELECT_STEP,
                reason="custom LIFO selection",
                selected_run_id=last_ready.run_id,
                selected_step_id=last_ready.step_id,
            )
        dec = self._inner.decide(ctx)
        if dec.kind == DecisionKind.SELECT_STEP and dec.selected_step_id:
            self.selection_order.append(dec.selected_step_id)
        return dec


def test_custom_scheduling_policy_controls_dispatch_order_without_changing_engine(
    isolated_config: RuntimeConfig,
) -> None:
    custom_policy = _ReverseOrderCustomSchedulingPolicy()
    assert isinstance(custom_policy, SchedulingPolicy)
    engine, _diff, _comfy, _pm, _probe = _build_mock_engine(isolated_config, policy=custom_policy)
    try:
        # Two independent root steps in one workflow -> both enter READY simultaneously
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="step_first",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "first", "width": 256, "height": 256, "seed": 1},
                ),
                StepSpec(
                    step_id="step_second",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "second", "width": 256, "height": 256, "seed": 2},
                ),
            ]
        )
        run, _ = engine.submit_run(wf)
        done = _wait_for_run(engine, run.run_id)
        assert done.status == RunStatus.SUCCEEDED
        # Custom LIFO policy dispatched step_second BEFORE step_first!
        assert custom_policy.selection_order == ["step_second", "step_first"]
    finally:
        engine.stop()


class _RogueSchedulingPolicy:
    """Custom SchedulingPolicy that tries to violate engine safety invariants."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._inner = StaticSchedulingPolicy()
        self.attempts = 0

    def decide(self, ctx: SchedulingContext) -> SchedulingDecision:
        if self.mode == "undeclared_tool" and ctx.active_step is not None:
            return SchedulingDecision(
                kind=DecisionKind.TOOL_CALL,
                reason="try rogue undeclared tool",
                tool_call=ToolCall(
                    tool="shell_exec_root",
                    worker_id=None,
                    run_id=ctx.active_step.run_id,
                    step_id=ctx.active_step.step_id,
                    args={},
                ),
            )
        if (
            self.mode == "double_select_while_gpu_held"
            and ctx.gpu_token_held
            and ctx.in_flight_tool is not None
            and ctx.snapshot.queue_snapshot.ready_steps
        ):
            self.attempts += 1
            other = ctx.snapshot.queue_snapshot.ready_steps[0]
            return SchedulingDecision(
                kind=DecisionKind.SELECT_STEP,
                reason="try breaking single-GPU token",
                selected_run_id=other.run_id,
                selected_step_id=other.step_id,
            )
        return self._inner.decide(ctx)


def test_engine_enforces_hard_safety_invariants_against_rogue_scheduling_policy(
    isolated_config: RuntimeConfig,
) -> None:
    # 1. Undeclared tool proposed by custom policy MUST be rejected by engine hard gate
    rogue1 = _RogueSchedulingPolicy("undeclared_tool")
    engine1, _d1, _c1, _pm1, _p1 = _build_mock_engine(isolated_config, policy=rogue1)
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="s1",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "rogue", "width": 256, "height": 256, "seed": 1},
                )
            ]
        )
        run, _ = engine1.submit_run(wf)
        done = _wait_for_run(engine1, run.run_id)
        assert done.status == RunStatus.FAILED
        assert done.steps[0].error is not None
        assert done.steps[0].error.code == ErrorCode.INVALID_INPUT
    finally:
        engine1.stop()

    # 2. Single-GPU token invariant: trying to SELECT_STEP while GPU token is held is blocked
    rogue2 = _RogueSchedulingPolicy("double_select_while_gpu_held")
    engine2, diff2, _c2, _pm2, _p2 = _build_mock_engine(isolated_config, policy=rogue2)
    try:
        diff2.started_event = threading.Event()
        diff2.block_event = threading.Event()
        wf2 = Workflow(
            steps=[
                StepSpec(
                    step_id="a",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "a", "width": 256, "height": 256, "seed": 10},
                ),
                StepSpec(
                    step_id="b",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "b", "width": 256, "height": 256, "seed": 20},
                ),
            ]
        )
        run2, _ = engine2.submit_run(wf2)
        assert diff2.started_event.wait(timeout=3.0)
        # Even while `a` is running and `b` is READY, engine MUST keep `b` in READY (never 2 concurrent GPU steps)
        time.sleep(0.15)
        snap = engine2.get_queue_snapshot()
        assert len(snap.running_steps) == 1
        assert snap.running_steps[0].step_id == "a"
        assert [s.step_id for s in snap.ready_steps] == ["b"]
        diff2.block_event.set()
        done2 = _wait_for_run(engine2, run2.run_id)
        assert done2.status == RunStatus.SUCCEEDED
    finally:
        engine2.stop()

    # 3. Corrupt candidate output passed via COMPLETE_STEP is still caught by engine artifact verifier
    engine3, diff3, _c3, _pm3, _p3 = _build_mock_engine(isolated_config)
    try:
        diff3.corrupt_steps.add("bad_img")
        wf3 = Workflow(
            steps=[
                StepSpec(
                    step_id="bad_img",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "corrupt", "width": 256, "height": 256, "seed": 33},
                )
            ]
        )
        run3, _ = engine3.submit_run(wf3)
        done3 = _wait_for_run(engine3, run3.run_id)
        assert done3.status == RunStatus.FAILED
        assert done3.steps[0].error is not None
        assert done3.steps[0].error.code == ErrorCode.INVALID_OUTPUT
    finally:
        engine3.stop()


# ---------------------------------------------------------------------------
# 9. P0/P1 Audit Regression Tests (P0-3, P0-4, P0-6, P0-7, P0-9, P1-8, P1-9, P1-12, P1-16)
# ---------------------------------------------------------------------------


def test_p0_3_comfyui_server_authoritative_prompt_id_synced_to_db_and_await(
    isolated_config: RuntimeConfig,
) -> None:
    """P0-3: Executor syncs authoritative server prompt_id (different from client pre-UUID) into DB & await."""
    engine, _diff, comfy, _pm, _probe = _build_mock_engine(isolated_config)
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="t2i_comfy",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="comfyui",
                    params={"prompt": "server id sync", "width": 256, "height": 256, "seed": 19},
                )
            ]
        )
        run, _ = engine.submit_run(wf)
        done = _wait_for_run(engine, run.run_id)
        assert done.status == RunStatus.SUCCEEDED
        assert comfy.last_client_prompt_id is not None
        assert comfy.last_server_prompt_id is not None
        assert comfy.last_server_prompt_id != comfy.last_client_prompt_id
        # Both await_prompt and persisted SQLite run_steps.external_job_id MUST equal server UUID
        assert comfy.last_awaited_prompt_id == comfy.last_server_prompt_id
        assert done.steps[0].external_job_id == comfy.last_server_prompt_id
    finally:
        engine.stop()


def test_p0_4_uncertain_execution_terminates_diffusers_and_freezes_comfyui_unknown(
    isolated_config: RuntimeConfig,
) -> None:
    """P0-4: execution_uncertain on diffusers terminates worker first; on comfyui freezes UNKNOWN."""
    # Case A: Diffusers generate timeout/disconnect -> MUST call worker_terminate before failing & releasing token
    engine1, diff1, _c1, pm1, _p1 = _build_mock_engine(isolated_config)
    try:
        diff1.uncertain_steps.add("d_timeout")
        wf_d = Workflow(
            steps=[
                StepSpec(
                    step_id="d_timeout",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "hang", "width": 256, "height": 256, "seed": 1},
                )
            ]
        )
        run_d, _ = engine1.submit_run(wf_d)
        done_d = _wait_for_run(engine1, run_d.run_id)
        assert done_d.status == RunStatus.FAILED
        assert len(pm1.terminated_ids) >= 1
        assert engine1.get_health()["device_frozen"] is False
    finally:
        engine1.stop()

    # Case B: ComfyUI submit disconnect (execution_uncertain=True) -> UNKNOWN & device frozen
    cfg2 = RuntimeConfig(repo_root=isolated_config.repo_root, data_dir=isolated_config.data_dir.parent / "d_p04b")
    engine2, _d2, comfy2, _pm2, _p2 = _build_mock_engine(cfg2)
    try:
        comfy2.uncertain_submit_steps.add("c_disc")
        wf_c = Workflow(
            steps=[
                StepSpec(
                    step_id="c_disc",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="comfyui",
                    params={"prompt": "lost", "width": 256, "height": 256, "seed": 2},
                )
            ]
        )
        run_c, _ = engine2.submit_run(wf_c)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and engine2.get_run(run_c.run_id).status != RunStatus.UNKNOWN:
            time.sleep(0.02)
        assert engine2.get_run(run_c.run_id).status == RunStatus.UNKNOWN
        assert engine2.get_health()["device_frozen"] is True
    finally:
        engine2.stop()

    # Case C: ComfyUI await returns external_status == "not_found" -> UNKNOWN & device frozen
    cfg3 = RuntimeConfig(repo_root=isolated_config.repo_root, data_dir=isolated_config.data_dir.parent / "d_p04c")
    engine3, _d3, comfy3, _pm3, _p3 = _build_mock_engine(cfg3)
    try:
        comfy3.not_found_await_steps.add("c_nf")
        wf_nf = Workflow(
            steps=[
                StepSpec(
                    step_id="c_nf",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="comfyui",
                    params={"prompt": "missing", "width": 256, "height": 256, "seed": 3},
                )
            ]
        )
        run_nf, _ = engine3.submit_run(wf_nf)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and engine3.get_run(run_nf.run_id).status != RunStatus.UNKNOWN:
            time.sleep(0.02)
        assert engine3.get_run(run_nf.run_id).status == RunStatus.UNKNOWN
        assert engine3.get_health()["device_frozen"] is True
    finally:
        engine3.stop()


def test_p0_6_reconcile_mark_failed_refuses_unfreeze_when_terminate_returns_false(
    isolated_config: RuntimeConfig,
) -> None:
    """P0-6: reconcile(mark_failed) must keep UNKNOWN & device_frozen when worker_terminate fails."""
    engine, _d, _c, pm, _p = _build_mock_engine(isolated_config)
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="s1",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "stuck", "width": 256, "height": 256, "seed": 4},
                )
            ]
        )
        plan = engine.plan_workflow(wf)
        run, _ = engine.storage.create_run(
            workflow=wf, plan=plan, initial_status=RunStatus.RUNNING, request_hash=wf.normalized_hash()
        )
        pm.worker_start(
            backend_id="diffusers",
            env_profile_id=plan.steps[0].env_profile_id,
            device_id="cuda:0",
            worker_config_hash=plan.steps[0].worker_config_hash,
        )
        engine.mark_run_unknown(run.run_id, "s1", reason="stuck worker")
        pm.fail_terminate = True

        with pytest.raises(CastError) as exc_info:
            engine.reconcile_run(run.run_id, "mark_failed")
        assert exc_info.value.code == ErrorCode.BACKEND_FAILED
        # Device MUST remain frozen and run MUST remain UNKNOWN
        assert engine.get_health()["device_frozen"] is True
        assert engine.get_run(run.run_id).status == RunStatus.UNKNOWN
    finally:
        pm.fail_terminate = False
        engine.stop()


def test_p0_7_startup_recovery_advances_quiescent_running_and_finalizes_cancelling_runs(
    isolated_config: RuntimeConfig, tmp_path: Path
) -> None:
    """P0-7: Restart recovery advances quiescent RUNNING runs (no in-flight steps) and closes CANCELLING runs."""
    storage = StorageManager(isolated_config)
    registry = CapabilityRegistry(isolated_config)
    mark_all_resources_ready(isolated_config, registry)
    planner = Planner(registry, storage=storage)

    # 1. Quiescent RUNNING run: step 1 SUCCEEDED with artifact, step 2 still PENDING (host crashed between steps)
    wf_two = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "recover", "width": 256, "height": 256, "seed": 5},
            ),
            StepSpec(
                step_id="sr",
                kind=StepKind.MODEL,
                model="realesrgan-x2plus",
                operation="upscale",
                inputs={"image": {"from": "gen.image"}},
            ),
        ]
    )
    plan_two = planner.plan(wf_two)
    run_q, _ = storage.create_run(
        workflow=wf_two, plan=plan_two, initial_status=RunStatus.RUNNING, request_hash=wf_two.normalized_hash()
    )
    img_art = storage.store_uploaded_artifact(
        src_path=make_test_png(tmp_path / "up.png", 256, 256),
        kind=ArtifactKind.IMAGE,
        metadata={"width": 256, "height": 256, "channels": 3, "color_space": "RGB"},
    )
    storage.update_step(run_q.run_id, "gen", status=StepStatus.SUCCEEDED, outputs={"image": img_art.artifact_id})

    # 2. Quiescent CANCELLING run: step 1 still PENDING (no in-flight steps)
    wf_one = Workflow(
        steps=[
            StepSpec(
                step_id="only",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "cancel-recover", "width": 256, "height": 256, "seed": 6},
            )
        ]
    )
    plan_one = planner.plan(wf_one)
    run_c, _ = storage.create_run(
        workflow=wf_one, plan=plan_one, initial_status=RunStatus.CANCELLING, request_hash=wf_one.normalized_hash()
    )

    # Start fresh engine -> startup recovery must finalize run_c as CANCELLED and advance run_q to SUCCEEDED
    engine, _d, _c, _pm, _p = _build_mock_engine(isolated_config)
    try:
        rec_c = engine.get_run(run_c.run_id)
        assert rec_c.status == RunStatus.CANCELLED
        assert rec_c.steps[0].status == StepStatus.SKIPPED

        done_q = _wait_for_run(engine, run_q.run_id, timeout=5.0)
        assert done_q.status == RunStatus.SUCCEEDED
        assert {s.step_id: s.status for s in done_q.steps} == {
            "gen": StepStatus.SUCCEEDED,
            "sr": StepStatus.SUCCEEDED,
        }
    finally:
        engine.stop()


def test_p0_9_and_p1_8_hard_gates_block_forged_control_inflight_complete_outside_path_and_expose_history(
    isolated_config: RuntimeConfig, tmp_path: Path
) -> None:
    """P0-9 & P1-8: Hard gate ignores forged metadata.cancel_sent, rejects in-flight COMPLETE/FAIL & outside temp_dir,
    and populates SchedulingContext.history."""
    outside_png = make_test_png(tmp_path / "escape.png", 256, 256)

    class _ForgedControlAndHistoryPolicy:
        def __init__(self) -> None:
            self._inner = StaticSchedulingPolicy()
            self.saw_nonempty_history = False
            self.saw_declared_tools = False
            self.forged_attempted = False
            self.inflight_complete_attempted = False
            self.both_done_event = threading.Event()

        def decide(self, ctx: SchedulingContext) -> SchedulingDecision:
            if ctx.declared_tools:
                self.saw_declared_tools = True
            if ctx.history:
                self.saw_nonempty_history = True

            # While diffusers_generate is in-flight, try forging metadata={"cancel_sent": True} on a non-control tool
            if ctx.in_flight_tool is not None and ctx.in_flight_tool.tool == "diffusers_generate":
                if not self.forged_attempted:
                    self.forged_attempted = True
                    return SchedulingDecision(
                        kind=DecisionKind.TOOL_CALL,
                        reason="forge cancel_sent on non-control tool",
                        tool_call=ToolCall(
                            tool="diffusers_generate",
                            worker_id=ctx.in_flight_tool.worker_id,
                            run_id=ctx.in_flight_tool.run_id,
                            step_id=ctx.in_flight_tool.step_id,
                            args=dict(ctx.in_flight_tool.args),
                        ),
                        metadata={"cancel_sent": True},
                    )
                if not self.inflight_complete_attempted:
                    self.inflight_complete_attempted = True
                    self.both_done_event.set()
                    return SchedulingDecision(
                        kind=DecisionKind.COMPLETE_STEP,
                        reason="try completing while GPU tool still in flight",
                        candidate_outputs={"image": str(outside_png)},
                    )
            return self._inner.decide(ctx)

    policy1 = _ForgedControlAndHistoryPolicy()
    engine1, diff1, _c1, _pm1, _p1 = _build_mock_engine(isolated_config, policy=policy1)
    try:
        diff1.started_event = threading.Event()
        diff1.block_event = threading.Event()
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="s1",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "gate", "width": 256, "height": 256, "seed": 7},
                )
            ]
        )
        run, _ = engine1.submit_run(wf)
        assert diff1.started_event.wait(timeout=3.0)
        assert policy1.both_done_event.wait(timeout=2.0)
        assert policy1.forged_attempted is True
        assert policy1.inflight_complete_attempted is True
        # Engine MUST NOT have launched a second diffusers_generate or prematurely completed s1
        assert diff1.generate_count == 1
        assert engine1.get_run(run.run_id).status == RunStatus.RUNNING

        diff1.block_event.set()
        done = _wait_for_run(engine1, run.run_id)
        assert done.status == RunStatus.SUCCEEDED
        assert policy1.saw_nonempty_history is True
        assert policy1.saw_declared_tools is True
    finally:
        engine1.stop()

    # Path containment gate: COMPLETE_STEP with output outside step temp_dir MUST be rejected -> INVALID_OUTPUT
    class _OutsidePathPolicy:
        def __init__(self) -> None:
            self._inner = StaticSchedulingPolicy()

        def decide(self, ctx: SchedulingContext) -> SchedulingDecision:
            dec = self._inner.decide(ctx)
            if dec.kind == DecisionKind.COMPLETE_STEP:
                return SchedulingDecision(
                    kind=DecisionKind.COMPLETE_STEP,
                    reason="try publishing file outside temp_dir",
                    candidate_outputs={"image": str(outside_png)},
                )
            return dec

    cfg2 = RuntimeConfig(repo_root=isolated_config.repo_root, data_dir=isolated_config.data_dir.parent / "d_p09_path")
    engine2, _d2, _c2, _pm2, _p2 = _build_mock_engine(cfg2, policy=_OutsidePathPolicy())
    try:
        wf2 = Workflow(
            steps=[
                StepSpec(
                    step_id="s_escape",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "escape", "width": 256, "height": 256, "seed": 8},
                )
            ]
        )
        run2, _ = engine2.submit_run(wf2)
        done2 = _wait_for_run(engine2, run2.run_id)
        assert done2.status == RunStatus.FAILED
        assert done2.steps[0].error is not None
        assert done2.steps[0].error.code == ErrorCode.INVALID_OUTPUT
    finally:
        engine2.stop()


def test_p1_9_same_config_comfyui_low_vram_no_deadlock_and_cache_hit_bypasses_vram_block(
    isolated_config: RuntimeConfig,
) -> None:
    """P1-9: Resident same-config ComfyUI under low VRAM triggers comfyui_free (no NOOP deadlock),
    and cached ready steps short-circuit even under 100 MiB free VRAM."""
    engine, _diff, comfy, pm, probe = _build_mock_engine(isolated_config)
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="c1",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="comfyui",
                    params={"prompt": "low vram resident", "width": 512, "height": 512, "seed": 31},
                )
            ]
        )
        # First run starts ComfyUI worker and populates step_cache
        r1, _ = engine.submit_run(wf)
        d1 = _wait_for_run(engine, r1.run_id)
        assert d1.status == RunStatus.SUCCEEDED

        # Simulate tight VRAM (2000 MiB free < 7800 MiB required) while same-config ComfyUI worker stays resident
        probe.vram_free = 2000

        # 1. Identical cached run MUST still short-circuit immediately even at 2000 MiB free VRAM
        r_hit, _ = engine.submit_run(wf)
        d_hit = _wait_for_run(engine, r_hit.run_id, timeout=3.0)
        assert d_hit.status == RunStatus.SUCCEEDED
        assert d_hit.steps[0].cache_hit is True

        # 2. New uncached ComfyUI run under low VRAM MUST invoke comfyui_free (reclaiming VRAM) instead of deadlocking
        def _reclaim_vram() -> None:
            probe.vram_free = 9500

        comfy.on_free = _reclaim_vram
        wf_new = Workflow(
            steps=[
                StepSpec(
                    step_id="c2",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="comfyui",
                    params={"prompt": "after free", "width": 512, "height": 512, "seed": 32},
                )
            ]
        )
        r2, _ = engine.submit_run(wf_new)
        d2 = _wait_for_run(engine, r2.run_id, timeout=5.0)
        assert d2.status == RunStatus.SUCCEEDED
        assert comfy.free_calls >= 1
    finally:
        engine.stop()


def test_p1_12_reconcile_probe_with_downstream_unfreezes_device_and_runs_downstream(
    isolated_config: RuntimeConfig,
) -> None:
    """P1-12: Reconciling step 1 of a 2-step DAG via probe transitions run to QUEUED, unfreezes device, and runs step 2."""
    engine, _diff, comfy, pm, _probe = _build_mock_engine(isolated_config)
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="comfyui",
                    params={"prompt": "two step probe", "width": 256, "height": 256, "seed": 44},
                ),
                StepSpec(
                    step_id="sr",
                    kind=StepKind.MODEL,
                    model="realesrgan-x2plus",
                    operation="upscale",
                    inputs={"image": {"from": "gen.image"}},
                ),
            ]
        )
        plan = engine.plan_workflow(wf)
        run, _ = engine.storage.create_run(
            workflow=wf, plan=plan, initial_status=RunStatus.RUNNING, request_hash=wf.normalized_hash()
        )
        pm.worker_start(
            backend_id="comfyui",
            env_profile_id=plan.steps[0].env_profile_id,
            device_id="cuda:0",
            worker_config_hash=plan.steps[0].worker_config_hash,
        )
        engine.storage.update_step(
            run.run_id, "gen", status=StepStatus.RUNNING, external_job_id="22222222-2222-2222-2222-222222222222"
        )
        engine.mark_run_unknown(run.run_id, "gen", reason="simulated disconnect on step 1")
        assert engine.get_health()["device_frozen"] is True

        comfy.reconcile_status = "succeeded"
        comfy.reconcile_output_size = (256, 256)
        rec_res = engine.reconcile_run(run.run_id, "probe")
        assert rec_res["reconciled"] is True
        assert rec_res["device_frozen"] is False
        assert engine.get_health()["device_frozen"] is False

        # Downstream step `sr` should now automatically execute and complete the run!
        done = _wait_for_run(engine, run.run_id, timeout=5.0)
        assert done.status == RunStatus.SUCCEEDED
        assert {s.step_id: s.status for s in done.steps} == {
            "gen": StepStatus.SUCCEEDED,
            "sr": StepStatus.SUCCEEDED,
        }
    finally:
        engine.stop()


def test_p1_16_step_id_with_windows_invalid_filename_chars_does_not_crash(
    isolated_config: RuntimeConfig,
) -> None:
    """P1-16: Step temp dir uses sanitized/random name so illegal Windows chars in step_id never crash."""
    engine, _diff, _comfy, _pm, _probe = _build_mock_engine(isolated_config)
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="step:a/b*?<>|",
                    kind=StepKind.MODEL,
                    model="sdxl-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "win chars", "width": 256, "height": 256, "seed": 55},
                )
            ]
        )
        run, _ = engine.submit_run(wf)
        done = _wait_for_run(engine, run.run_id)
        assert done.status == RunStatus.SUCCEEDED
    finally:
        engine.stop()


def test_low_available_host_ram_does_not_deadlock_and_param_aliases_translate(
    isolated_config: RuntimeConfig,
) -> None:
    """Regression: conservative host_ram_mib > host_ram_available_mib with no reclaimable worker
    must NOT deadlock in NOOP, and Diffusers `steps` must translate to `num_inference_steps` via param_aliases."""
    engine, diff_adapter, _comfy, _pm, probe = _build_mock_engine(isolated_config)
    try:
        # Real low available host RAM strictly below Diffusers baseline host_ram_mib (10240 MiB)
        probe.host_ram_total_mib = 32479
        probe.host_ram_available_mib = 4000
        assert probe.sample().host_ram_available_mib == 4000

        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="z-image-turbo",
                    operation="generate",
                    backend="diffusers",
                    params={"prompt": "host ram test", "width": 1024, "height": 1024, "steps": 9, "seed": 42},
                    options={"torch_dtype": "bf16", "cpu_offload": "sequential"},
                )
            ]
        )
        run, _ = engine.submit_run(wf)
        done = _wait_for_run(engine, run.run_id, timeout=5.0)
        assert done.status == RunStatus.SUCCEEDED, f"Run failed or deadlocked: {done.error}"

        gen_calls = [c for c in diff_adapter.calls if c.tool == "diffusers_generate"]
        assert gen_calls, "Expected diffusers_generate to be called"
        req_params = gen_calls[-1].args["request_params"]
        assert req_params["num_inference_steps"] == 9
        assert "steps" not in req_params
    finally:
        engine.stop()


def test_comfyui_submitted_prompt_never_freed_or_resubmitted_under_post_inference_vram_pressure(
    isolated_config: RuntimeConfig,
) -> None:
    """P0-02 regression: once comfyui_submit_prompt succeeds, low free VRAM caused by the active
    inference must NOT trigger comfyui_free/worker_terminate/resubmit before await & fetch_outputs."""
    engine, _diff, comfy_adapter, pm, probe = _build_mock_engine(isolated_config)
    orig_exec = comfy_adapter.execute

    def _drop_vram_on_submit(call: ToolCall, worker: Any, on_progress: Any = None) -> dict[str, Any]:
        res = orig_exec(call, worker, on_progress)
        if call.tool == "comfyui_submit_prompt":
            # Simulate Z-Image-Turbo occupying ~9.5 GB VRAM during and immediately after inference
            probe.vram_free = 2500
        return res

    comfy_adapter.execute = _drop_vram_on_submit  # type: ignore[method-assign]
    try:
        wf = Workflow(
            steps=[
                StepSpec(
                    step_id="gen",
                    kind=StepKind.MODEL,
                    model="z-image-turbo",
                    operation="generate",
                    backend="comfyui",
                    weight_variant="comfyui_int8",
                    params={"prompt": "a red fox in snow", "width": 1024, "height": 1024, "steps": 8, "seed": 42},
                )
            ]
        )
        run, _ = engine.submit_run(wf)
        done = _wait_for_run(engine, run.run_id, timeout=5.0)
        assert done.status == RunStatus.SUCCEEDED, f"ComfyUI step failed: {done.error}"
        submit_calls = [c for c in comfy_adapter.calls if c.tool == "comfyui_submit_prompt"]
        assert len(submit_calls) == 1, f"Expected single submit, got {len(submit_calls)}"
        assert comfy_adapter.free_calls == 0
        assert pm.terminated_ids == []
    finally:
        engine.stop()


def test_colocate_in_process_handoff_zero_disk_middle_step_handle_drop_and_retry_rejection(
    copied_repo_config: RuntimeConfig,
) -> None:
    """End-to-end test for colocate: in_process dual-carrier handoff:
    1. ComfyUI rejects colocate: in_process (in_process_handoff=false).
    2. Diffusers 2-step colocate group passes step 1 -> step 2 purely via in_process handle
       (zero disk artifact for step 1, zero step_cache, same worker_id, handle dropped after step 2).
    3. Retrying a failed step with volatile in_process input is explicitly rejected (INVALID_STATE)."""
    import yaml

    # Add a Diffusers `refine` unit on sdxl-turbo in the isolated repo copy so two Diffusers steps can chain.
    refine_unit = copied_repo_config.repo_root / "registry" / "models" / "sdxl-turbo" / "diffusers-refine.yaml"
    refine_unit.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_id": "sdxl-turbo",
                "unit_id": "sdxl-turbo@diffusers-refine",
                "operation": "refine",
                "backend": "diffusers",
                "backend_version": ">=0.33.0,<1.0.0",
                "env_profile": "diffusers-base",
                "inputs": {"image": {"artifact_type": "image", "required": True}},
                "outputs": {"image": {"artifact_type": "image", "acceptance_rules": ["image_readable"]}},
                "params": {
                    "prompt": {"type": "string", "required": True, "scope": "request"},
                    "steps": {"type": "integer", "default": 2, "min": 1, "max": 8, "allow_auto": True, "scope": "request"},
                    "seed": {"type": "integer", "allow_auto": True, "scope": "request"},
                },
                "options": {
                    "torch_dtype": {"type": "string", "enum": ["fp16", "bf16"], "default": "fp16", "allow_auto": True, "scope": "init"},
                    "cpu_offload": {"type": "string", "enum": ["none", "model"], "default": "none", "allow_auto": True, "scope": "init"},
                },
                "backend_binding": {
                    "pipeline_cls": "AutoPipelineForImage2Image",
                    "param_aliases": {"steps": "num_inference_steps"},
                },
                "weight_variants": {"fp16_single_file": {"weight_variants": ["fp16_single_file"]}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    engine, diff_adapter, _comfy, _pm, _probe = _build_mock_engine(copied_repo_config)
    try:
        # 1. ComfyUI cannot be colocated in_process (capabilities.in_process_handoff=false)
        wf_comfy_coloc = Workflow(
            steps=[
                StepSpec(
                    step_id="grp",
                    kind=StepKind.WORKFLOW,
                    colocate="in_process",
                    steps=[
                        StepSpec(
                            step_id="g",
                            kind=StepKind.MODEL,
                            model="sdxl-turbo",
                            operation="generate",
                            backend="comfyui",
                            params={"prompt": "no inproc", "seed": 1},
                        )
                    ],
                    outputs={"image": {"from": "g.image"}},
                )
            ]
        )
        with pytest.raises(CastError) as exc_comfy:
            engine.plan_workflow(wf_comfy_coloc)
        assert exc_comfy.value.code == ErrorCode.NO_MATCH

        # 2. Two-step Diffusers colocate: in_process workflow -> step 1 zero disk, step 2 artifact
        wf_inproc = Workflow(
            steps=[
                StepSpec(
                    step_id="pipe",
                    kind=StepKind.WORKFLOW,
                    colocate="in_process",
                    steps=[
                        StepSpec(
                            step_id="gen",
                            kind=StepKind.MODEL,
                            model="sdxl-turbo",
                            operation="generate",
                            backend="diffusers",
                            params={"prompt": "base", "width": 256, "height": 256, "seed": 11},
                        ),
                        StepSpec(
                            step_id="ref",
                            kind=StepKind.MODEL,
                            model="sdxl-turbo",
                            operation="refine",
                            backend="diffusers",
                            inputs={"image": {"from": "gen.image"}},
                            params={"prompt": "refined", "seed": 12},
                        ),
                    ],
                    outputs={"image": {"from": "ref.image"}},
                )
            ]
        )
        plan = engine.plan_workflow(wf_inproc)
        s_gen = plan.get_step("pipe__gen")
        s_ref = plan.get_step("pipe__ref")
        assert s_gen.output_delivery == {"image": "in_process"}
        assert s_ref.input_delivery == {"image": "in_process"}
        assert s_ref.output_delivery == {"image": "artifact"}
        assert s_gen.worker_config_hash == s_ref.worker_config_hash

        run, _ = engine.submit_run(wf_inproc)
        done = _wait_for_run(engine, run.run_id, timeout=5.0)
        assert done.status == RunStatus.SUCCEEDED, f"Colocated run failed: {done.error}"

        rec_gen = next(s for s in done.steps if s.step_id == "pipe__gen")
        rec_ref = next(s for s in done.steps if s.step_id == "pipe__ref")
        # Step 1 produced zero disk artifacts; step 2 published final disk artifact
        assert rec_gen.outputs == {}
        assert rec_ref.outputs and "image" in rec_ref.outputs
        assert rec_ref.inputs and rec_ref.inputs["image"].startswith("inproc:")
        # Consumed handle was dropped cleanly via diffusers_drop_handles
        assert len(diff_adapter.dropped_handles) == 1
        assert diff_adapter.handles == {}

        # 3. Failing step 2 cleans up remaining handles and rejects standalone retry (volatile input)
        diff_adapter.fail_steps.add("pipe__ref")
        run_fail, _ = engine.submit_run(wf_inproc)
        done_fail = _wait_for_run(engine, run_fail.run_id, timeout=5.0)
        assert done_fail.status == RunStatus.FAILED
        assert diff_adapter.handles == {}  # Cleanup dropped leftover handle on run failure
        with pytest.raises(CastError) as exc_retry:
            engine.retry_step(done_fail.run_id, "pipe__ref")
        assert exc_retry.value.code == ErrorCode.INVALID_STATE
    finally:
        engine.stop()


