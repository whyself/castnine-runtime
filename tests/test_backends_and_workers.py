"""Unit tests for Diffusers & ComfyUI backend bridges, ProcessManager, and ToolDispatcher."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import ProgressEvent, ToolCall, ToolStatus
from cast_runtime.workers.base import ManagedWorker
from cast_runtime.workers.process_manager import (
    ProcessManager,
    Win32JobObject,
    build_comfyui_command,
    build_worker_env,
    is_pid_alive,
    terminate_process_tree,
)
from cast_runtime.workers.registry_tools import ToolDispatcher


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_png_bytes(width: int = 32, height: int = 32) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 200, 50)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Diffusers Worker Protocol, Fresh Generator, Cooperative Cancel, CUDA Gate & Release
# ---------------------------------------------------------------------------


class _FakeGenerator:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> _FakeGenerator:
        self.seed = seed
        return self


class _FakeTorch:
    Generator = _FakeGenerator

    class cuda:
        cleared = 0

        @staticmethod
        def is_available() -> bool:
            return True

        @classmethod
        def empty_cache(cls) -> None:
            cls.cleared += 1


class _FakePipe:
    def __init__(self, *, step_delay: float = 0.0) -> None:
        self._interrupt = False
        self.step_delay = step_delay
        self.seen_generators: list[_FakeGenerator] = []
        self.step_started = threading.Event()
        self.allow_next_step = threading.Event()
        self.allow_next_step.set()

    def __call__(
        self,
        *,
        prompt: str = "",
        num_inference_steps: int = 2,
        generator: Any = None,
        callback_on_step_end: Any = None,
        **_kwargs: Any,
    ) -> Any:
        if generator is not None:
            self.seen_generators.append(generator)
        for idx in range(num_inference_steps):
            self.step_started.set()
            self.allow_next_step.wait(timeout=5.0)
            if self.step_delay:
                time.sleep(self.step_delay)
            if callback_on_step_end is not None:
                callback_on_step_end(self, idx, 0, {})
            if self._interrupt:
                break

        class _Out:
            images = [Image.new("RGB", (32, 32), (100, 150, 200))]

        return _Out()


def test_diffusers_worker_protocol_fresh_generator_cancel_and_release(
    isolated_config: RuntimeConfig, tmp_path: Path
) -> None:
    worker_mod = _load_module(
        "test_diffusers_worker_entry",
        isolated_config.backends_dir / "diffusers" / "worker_entry.py",
    )
    tools_mod = _load_module(
        "test_diffusers_tools",
        isolated_config.backends_dir / "diffusers" / "tools.py",
    )

    loaded_pipes: list[_FakePipe] = []

    def _fake_loader(model_path: str, config_dir: str | None, cls_name: str, init_opts: dict[str, Any]):
        pipe = _FakePipe()
        loaded_pipes.append(pipe)
        return pipe, _FakeTorch

    state = worker_mod.DiffusersWorkerState(pipeline_loader=_fake_loader)
    server = worker_mod.create_server("127.0.0.1", 0, state=state)
    host, port = server.server_address[:2]
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    srv_thread.start()

    try:
        endpoint = f"http://{host}:{port}"
        adapter = tools_mod.DiffusersAdapter()
        worker = ManagedWorker(
            worker_id="wrk_diff_test",
            backend_id="diffusers",
            env_profile_id="diffusers-base",
            device_id="cuda:0",
            worker_config_hash="wcfg_1",
            pid=12345,
            endpoint=endpoint,
            process=None,
        )

        # 1. Load + hot reuse on identical instance_fingerprint
        res1 = adapter.execute(
            ToolCall(
                tool="diffusers_load",
                worker_id=worker.worker_id,
                args={
                    "model_path": "fake.safetensors",
                    "pipeline_cls": "StableDiffusionXLPipeline",
                    "instance_fingerprint": "fp_alpha",
                    "init_options": {"torch_dtype": "fp16"},
                },
            ),
            worker,
        )
        assert res1["loaded_fingerprint"] == "fp_alpha"
        assert res1["reused"] is False
        assert len(loaded_pipes) == 1

        res2 = adapter.execute(
            ToolCall(
                tool="diffusers_load",
                worker_id=worker.worker_id,
                args={
                    "model_path": "fake.safetensors",
                    "pipeline_cls": "StableDiffusionXLPipeline",
                    "instance_fingerprint": "fp_alpha",
                },
            ),
            worker,
        )
        assert res2["reused"] is True
        assert len(loaded_pipes) == 1

        # 2. Two generates with hot-reused pipeline must construct a FRESH CPU Generator per call
        progress_events: list[ProgressEvent] = []
        out_dir_1 = tmp_path / "gen1"
        gen1 = adapter.execute(
            ToolCall(
                call_id="call_gen_1",
                tool="diffusers_generate",
                worker_id=worker.worker_id,
                run_id="run_1",
                step_id="s1",
                args={
                    "instance_fingerprint": "fp_alpha",
                    "request_params": {"prompt": "cat", "seed": 42, "num_inference_steps": 2},
                    "output_dir": str(out_dir_1),
                },
            ),
            worker,
            on_progress=progress_events.append,
        )
        assert Path(gen1["outputs"]["image"]).is_file()
        assert len(progress_events) == 2

        out_dir_2 = tmp_path / "gen2"
        adapter.execute(
            ToolCall(
                call_id="call_gen_2",
                tool="diffusers_generate",
                worker_id=worker.worker_id,
                run_id="run_1",
                step_id="s2",
                args={
                    "instance_fingerprint": "fp_alpha",
                    "request_params": {"prompt": "dog", "seed": 42, "num_inference_steps": 1},
                    "output_dir": str(out_dir_2),
                },
            ),
            worker,
        )
        pipe = loaded_pipes[0]
        assert len(pipe.seen_generators) == 2
        assert pipe.seen_generators[0] is not pipe.seen_generators[1]
        assert pipe.seen_generators[0].device == "cpu"
        assert pipe.seen_generators[0].seed == 42
        assert pipe.seen_generators[1].seed == 42

        # 3. Concurrent cooperative cancel discards outputs and writes NO files
        pipe.step_started.clear()
        pipe.allow_next_step.clear()
        out_dir_cancel = tmp_path / "gen_cancel"
        gen_exc: list[BaseException] = []

        def _run_slow_gen() -> None:
            try:
                adapter.execute(
                    ToolCall(
                        call_id="call_slow",
                        tool="diffusers_generate",
                        worker_id=worker.worker_id,
                        run_id="run_1",
                        step_id="s3",
                        args={
                            "instance_fingerprint": "fp_alpha",
                            "request_params": {"prompt": "slow", "seed": 7, "num_inference_steps": 5},
                            "output_dir": str(out_dir_cancel),
                        },
                    ),
                    worker,
                )
            except BaseException as exc:  # noqa: BLE001
                gen_exc.append(exc)

        t = threading.Thread(target=_run_slow_gen)
        t.start()
        assert pipe.step_started.wait(timeout=3.0)

        cancel_res = adapter.execute(
            ToolCall(
                tool="diffusers_cancel",
                worker_id=worker.worker_id,
                args={"call_id": "call_slow"},
            ),
            worker,
        )
        assert cancel_res["accepted"] is True
        assert cancel_res["cooperative"] is True
        assert pipe._interrupt is True

        pipe.allow_next_step.set()
        t.join(timeout=5.0)
        assert len(gen_exc) == 1
        assert isinstance(gen_exc[0], CastError)
        assert gen_exc[0].code == ErrorCode.CANCELLED
        assert not out_dir_cancel.exists() or list(out_dir_cancel.iterdir()) == []

        # 4. Release clears loaded_fingerprint & invokes CUDA cache cleanup
        cleared_before = _FakeTorch.cuda.cleared
        rel_res = adapter.execute(
            ToolCall(tool="diffusers_release", worker_id=worker.worker_id, args={}),
            worker,
        )
        assert rel_res["released"] is True
        assert rel_res["cleared_fingerprint"] == "fp_alpha"
        assert _FakeTorch.cuda.cleared > cleared_before
    finally:
        server.shutdown()
        server.server_close()


def test_diffusers_worker_rejects_silent_cpu_fallback_when_cuda_unavailable(
    isolated_config: RuntimeConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1-3 regression: Diffusers default loader must fail loudly instead of silently falling back to CPU."""
    worker_mod = _load_module(
        "test_diffusers_worker_cpu_gate",
        isolated_config.backends_dir / "diffusers" / "worker_entry.py",
    )

    class _NoCudaTorch:
        float16 = "fp16"

        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

    class _DummyPipeCls:
        @staticmethod
        def from_pretrained(*_a: Any, **_kw: Any) -> Any:
            return object()

    class _DummyDiffusers:
        DiffusionPipeline = _DummyPipeCls

    monkeypatch.setitem(sys.modules, "torch", _NoCudaTorch)
    monkeypatch.setitem(sys.modules, "diffusers", _DummyDiffusers)

    with pytest.raises(RuntimeError, match="CUDA"):
        worker_mod._default_pipeline_loader(
            str(tmp_path),
            None,
            "DiffusionPipeline",
            {"torch_dtype": "fp16", "cpu_offload": "none"},
        )


def test_execution_uncertain_flag_on_diffusers_and_comfyui_disconnects(
    isolated_config: RuntimeConfig, tmp_path: Path
) -> None:
    """P0-4 regression: timeouts/disconnects during generate/submit/await MUST set execution_uncertain=True."""
    diff_mod = _load_module("test_diff_uncertain", isolated_config.backends_dir / "diffusers" / "tools.py")
    comfy_mod = _load_module("test_comfy_uncertain", isolated_config.backends_dir / "comfyui" / "tools.py")

    def _timeout_transport(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout")

    timeout_client = lambda timeout: httpx.Client(transport=httpx.MockTransport(_timeout_transport), timeout=timeout)

    diff_adapter = diff_mod.DiffusersAdapter(client_factory=timeout_client)
    diff_worker = ManagedWorker(
        worker_id="w_d", backend_id="diffusers", env_profile_id="diffusers-base",
        device_id="cuda:0", worker_config_hash="h", pid=1, endpoint="http://127.0.0.1:19999", process=None,
    )
    with pytest.raises(CastError) as exc_diff:
        diff_adapter.execute(
            ToolCall(
                tool="diffusers_generate", worker_id="w_d", step_id="s1",
                args={"instance_fingerprint": "fp", "request_params": {"prompt": "x", "seed": 1}, "output_dir": str(tmp_path)},
            ),
            diff_worker,
        )
    assert exc_diff.value.details.get("execution_uncertain") is True

    comfy_adapter = comfy_mod.ComfyUIAdapter(client_factory=timeout_client)
    comfy_worker = ManagedWorker(
        worker_id="w_c", backend_id="comfyui", env_profile_id="comfyui-base",
        device_id="cuda:0", worker_config_hash="h", pid=2, endpoint="http://127.0.0.1:19998", process=None,
    )
    pid = str(uuid.uuid4())
    with pytest.raises(CastError) as exc_sub:
        comfy_adapter.execute(
            ToolCall(
                tool="comfyui_submit_prompt", worker_id="w_c", step_id="s1",
                args={"prompt_id": pid, "workflow_api_json": {"1": {}}, "client_id": "c1"},
            ),
            comfy_worker,
        )
    assert exc_sub.value.details.get("execution_uncertain") is True

    with pytest.raises(CastError) as exc_await:
        comfy_adapter.execute(
            ToolCall(
                tool="comfyui_await_prompt", worker_id="w_c", step_id="s1",
                args={"prompt_id": pid, "client_id": "c1"},
            ),
            comfy_worker,
        )
    assert exc_await.value.details.get("execution_uncertain") is True


# ---------------------------------------------------------------------------
# ComfyUI Launch Args & Zero-Invasion HTTP/WS Mock Bridge (ComfyUI v0.3.34 behavior)
# ---------------------------------------------------------------------------


def test_comfyui_command_flags_and_worker_env(tmp_path: Path) -> None:
    py = tmp_path / "python.exe"
    main_py = tmp_path / "main.py"
    extra_yaml = tmp_path / "extra.yaml"

    cmd_default = build_comfyui_command(py, main_py, 18188, extra_yaml, {"vram_mode": "default"})
    assert "--cache-none" in cmd_default
    assert "--extra-model-paths-config" in cmd_default
    assert "--normalvram" not in cmd_default
    assert "--lowvram" not in cmd_default

    cmd_low = build_comfyui_command(py, main_py, 18188, extra_yaml, {"vram_mode": "lowvram"})
    assert "--cache-none" in cmd_low
    assert "--lowvram" in cmd_low
    assert "--normalvram" not in cmd_low

    env = build_worker_env("cuda:0", tmp_path / "weights")
    assert env["CUDA_VISIBLE_DEVICES"] == "0"


def test_comfyui_http_ws_mock_bridge_v0334_server_prompt_id_and_lifecycle(
    isolated_config: RuntimeConfig, tmp_path: Path
) -> None:
    """P0-3 regression: mock ComfyUI v0.3.34 ignores requested prompt_id and issues a fresh server UUID."""
    tools_mod = _load_module(
        "test_comfyui_tools",
        isolated_config.backends_dir / "comfyui" / "tools.py",
    )

    recorded_requests: list[tuple[str, str, Any]] = []
    client_prompt_uuid = str(uuid.uuid4())
    server_prompt_uuid = str(uuid.uuid4())
    assert client_prompt_uuid != server_prompt_uuid
    png_bytes = make_png_bytes(64, 64)

    state: dict[str, Any] = {
        "queue_pending": [],
        "queue_running": [],
        "history": {},
        "submitted_nodes": [],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        body_json = None
        if request.content and request.headers.get("content-type", "").startswith("application/json"):
            body_json = json.loads(request.content.decode("utf-8"))
        recorded_requests.append((method, path, body_json))

        if method == "GET" and path == "/object_info":
            return httpx.Response(200, json={"LoadImage": {}, "UpscaleModelLoader": {}, "SaveImage": {}})
        if method == "GET" and path == "/models/checkpoints":
            return httpx.Response(200, json=["sd_xl_turbo_1.0_fp16.safetensors"])
        if method == "GET" and path == "/models/upscale_models":
            return httpx.Response(200, json=["RealESRGAN_x2plus.pth"])
        if method == "GET" and path == "/system_stats":
            return httpx.Response(200, json={"system": {"comfyui_version": "0.3.34"}})
        if method == "POST" and path == "/upload/image":
            return httpx.Response(200, json={"name": "uploaded.png", "subfolder": "", "type": "input"})
        if method == "POST" and path == "/prompt":
            # Mimic real ComfyUI v0.3.34: ignore body prompt_id and issue authoritative server_prompt_uuid
            state["submitted_nodes"] = list((body_json.get("prompt") or {}).keys())
            state["queue_running"] = [[1, server_prompt_uuid]]
            return httpx.Response(200, json={"prompt_id": server_prompt_uuid, "number": 1, "node_errors": {}})
        if method == "GET" and path == "/queue":
            return httpx.Response(
                200,
                json={
                    "queue_running": list(state["queue_running"]),
                    "queue_pending": list(state["queue_pending"]),
                },
            )
        if method == "GET" and path.startswith("/history/"):
            pid = path.split("/history/", 1)[1]
            if pid in state["history"]:
                return httpx.Response(200, json={pid: state["history"][pid]})
            return httpx.Response(200, json={})
        if method == "GET" and path == "/view":
            return httpx.Response(200, content=png_bytes, headers={"Content-Type": "image/png"})
        if method == "POST" and path == "/free":
            return httpx.Response(200, json={})
        if method == "POST" and path == "/queue":
            if body_json and "delete" in body_json:
                for del_id in body_json["delete"]:
                    state["queue_pending"] = [e for e in state["queue_pending"] if e[1] != del_id]
            return httpx.Response(200, json={})
        if method == "POST" and path == "/interrupt":
            for entry in state["queue_running"]:
                pid = entry[1]
                state["history"][pid] = {
                    "status": {"status_str": "error", "completed": True, "messages": [["execution_interrupted", {}]]},
                    "outputs": {},
                }
            state["queue_running"] = []
            return httpx.Response(200, json={})
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(_handler)

    class _FakeWS:
        def __init__(self, messages: list[Any]) -> None:
            self._msgs = list(messages)

        def __enter__(self) -> _FakeWS:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def recv(self, timeout: float = 1.0) -> Any:
            if self._msgs:
                msg = self._msgs.pop(0)
                if isinstance(msg, str) and '"node": null' in msg:
                    # Emit outputs ONLY for nodes actually present in the submitted graph
                    state["queue_running"] = []
                    outputs = {
                        nid: {"images": [{"filename": f"out_{nid}.png", "subfolder": "", "type": "output"}]}
                        for nid in state["submitted_nodes"]
                        if nid == "4"
                    }
                    state["history"][server_prompt_uuid] = {
                        "status": {"status_str": "success", "completed": True, "messages": []},
                        "outputs": outputs,
                    }
                return msg
            raise TimeoutError()

    ws_messages = [
        b"\x00\x00\x00\x01binary-preview-frame-ignored",
        json.dumps({"type": "executing", "data": {"prompt_id": server_prompt_uuid, "node": "4"}}),
        json.dumps({"type": "progress", "data": {"prompt_id": server_prompt_uuid, "value": 1, "max": 2, "node": "4"}}),
        json.dumps({"type": "executing", "data": {"prompt_id": server_prompt_uuid, "node": None}}),
    ]

    adapter = tools_mod.ComfyUIAdapter(
        client_factory=lambda timeout: httpx.Client(transport=transport, timeout=timeout),
        ws_connect=lambda url, open_timeout=10.0: _FakeWS(ws_messages),
    )
    worker = ManagedWorker(
        worker_id="wrk_comfy_test",
        backend_id="comfyui",
        env_profile_id="comfyui-base",
        device_id="cuda:0",
        worker_config_hash="wcfg_c1",
        pid=22222,
        endpoint="http://127.0.0.1:18188",
        process=None,
    )

    # 1. check_ready calls /object_info, /models/{folder}, /system_stats
    ready_res = adapter.execute(
        ToolCall(
            tool="comfyui_check_ready",
            worker_id=worker.worker_id,
            args={
                "required_nodes": ["LoadImage", "UpscaleModelLoader", "SaveImage"],
                "required_models": {
                    "checkpoints": ["sd_xl_turbo_1.0_fp16.safetensors"],
                    "upscale_models": ["RealESRGAN_x2plus.pth"],
                },
            },
        ),
        worker,
    )
    assert ready_res["ready"] is True
    assert ("GET", "/models/checkpoints", None) in recorded_requests
    assert ("GET", "/models/upscale_models", None) in recorded_requests

    # 2. submit_prompt rejects non-UUID and returns authoritative server prompt_id + external_job_id
    with pytest.raises(CastError) as exc_info:
        adapter.execute(
            ToolCall(
                tool="comfyui_submit_prompt",
                worker_id=worker.worker_id,
                args={"prompt_id": "NOT-A-UUID", "workflow_api_json": {}, "client_id": "c1"},
            ),
            worker,
        )
    assert exc_info.value.code == ErrorCode.INVALID_INPUT

    sub_res = adapter.execute(
        ToolCall(
            tool="comfyui_submit_prompt",
            worker_id=worker.worker_id,
            args={
                "prompt_id": client_prompt_uuid,
                "workflow_api_json": {"1": {"class_type": "LoadImage"}, "4": {"class_type": "SaveImage"}},
                "client_id": "c1",
            },
        ),
        worker,
    )
    assert sub_res["prompt_id"] == server_prompt_uuid
    assert sub_res["external_job_id"] == server_prompt_uuid

    # 3. await_prompt using authoritative server_prompt_uuid returns ONLY submitted node "4"
    progress_list: list[ProgressEvent] = []
    await_res = adapter.execute(
        ToolCall(
            tool="comfyui_await_prompt",
            worker_id=worker.worker_id,
            run_id="run_c1",
            step_id="sr",
            args={"prompt_id": server_prompt_uuid, "client_id": "c1"},
        ),
        worker,
        on_progress=progress_list.append,
    )
    assert await_res["external_status"] == "succeeded"
    assert list(await_res["output_refs"].keys()) == ["4"]
    assert len(progress_list) == 1 and progress_list[0].current == 1

    # 4. fetch_outputs downloads via GET /view
    out_dir = tmp_path / "comfy_out"
    fetched = adapter.execute(
        ToolCall(
            tool="comfyui_fetch_outputs",
            worker_id=worker.worker_id,
            args={
                "output_refs": await_res["output_refs"],
                "port_mapping": {"image": {"node_id": "4"}},
                "output_dir": str(out_dir),
            },
        ),
        worker,
    )
    assert Path(fetched["outputs"]["image"]).is_file()

    # 5. interrupt calls POST /queue delete + POST /interrupt and verifies stop
    pending_id = str(uuid.uuid4())
    state["queue_pending"] = [[2, pending_id]]
    state["queue_running"] = [[3, pending_id]]
    int_res = adapter.execute(
        ToolCall(
            tool="comfyui_interrupt",
            worker_id=worker.worker_id,
            args={"prompt_id": pending_id},
        ),
        worker,
    )
    assert int_res["deleted_from_queue"] is True
    assert int_res["interrupted"] is True
    assert int_res["stopped"] is True
    assert ("POST", "/queue", {"delete": [pending_id]}) in recorded_requests

    # 6. free calls POST /free
    free_res = adapter.execute(
        ToolCall(tool="comfyui_free", worker_id=worker.worker_id, args={}),
        worker,
    )
    assert free_res["accepted"] is True


# ---------------------------------------------------------------------------
# P0-5/P0-6/P1-11: Windows Process Tree Cleanup & workers_state.json Restart Recovery
# ---------------------------------------------------------------------------


def test_windows_process_tree_job_object_and_workers_state_restart_recovery(
    isolated_config: RuntimeConfig, tmp_path: Path
) -> None:
    # 1. Spawn a real parent + child Python process tree, assign Win32JobObject, terminate whole tree
    child_pid_file = tmp_path / "child_pid.txt"
    parent_script = (
        "import subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(child_pid_file)!r}).write_text(str(c.pid), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", parent_script])
    job = Win32JobObject.create_and_assign(proc)
    try:
        deadline = time.monotonic() + 5.0
        while not child_pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child_pid_file.is_file(), "Child process did not report PID"
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        assert is_pid_alive(proc.pid)
        assert is_pid_alive(child_pid)

        terminated, _code = terminate_process_tree(proc, grace_sec=2.0, job_handle=job)
        assert terminated is True
        # Wait briefly for OS PID reclamation
        for _ in range(20):
            if not is_pid_alive(proc.pid) and not is_pid_alive(child_pid):
                break
            time.sleep(0.05)
        assert not is_pid_alive(proc.pid)
        assert not is_pid_alive(child_pid)
    finally:
        if job is not None:
            job.close()
        if proc.poll() is None:
            proc.kill()

    # 2. Persist an alive worker into workers_state.json and verify a brand new ProcessManager recovers & kills it
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pm1 = ProcessManager(isolated_config)
        assert pm1.workers_temp_dir == isolated_config.temp_dir / "workers"
        state_file = pm1.workers_state_path
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(
            json.dumps(
                [
                    {
                        "worker_id": "wrk_orphan_1",
                        "backend_id": "diffusers",
                        "env_profile_id": "diffusers-base",
                        "device_id": "cuda:0",
                        "worker_config_hash": "wcfg_orphan",
                        "pid": orphan.pid,
                        "endpoint": "http://127.0.0.1:59991",
                        "started_at": "2026-12-14T00:00:00Z",
                    }
                ]
            ),
            encoding="utf-8",
        )

        # New ProcessManager instance simulates host service restart
        pm2 = ProcessManager(isolated_config)
        recovered = pm2.list_alive_workers()
        assert any(w.worker_id == "wrk_orphan_1" and w.pid == orphan.pid for w in recovered)

        # Terminate recovered orphan purely by PID and confirm real OS exit
        term_res = pm2.worker_terminate("wrk_orphan_1", grace_sec=2.0)
        assert term_res["terminated"] is True
        assert not is_pid_alive(orphan.pid)
        assert pm2.list_alive_workers() == []
    finally:
        if orphan.poll() is None:
            orphan.kill()


# ---------------------------------------------------------------------------
# ToolDispatcher Allowlist, Metadata API (P1-8), and Host Import Boundary
# ---------------------------------------------------------------------------


def test_tool_dispatcher_allowlist_metadata_and_missing_env(
    isolated_config: RuntimeConfig,
) -> None:
    dispatcher = ToolDispatcher(isolated_config)

    # P1-8: tool ownership & declared tools listing
    assert dispatcher.get_tool_owner_backend("diffusers_generate") == "diffusers"
    assert dispatcher.get_tool_owner_backend("comfyui_submit_prompt") == "comfyui"
    assert dispatcher.get_tool_owner_backend("worker_start") is None
    declared = dispatcher.list_declared_tools()
    declared_names = {t["name"] for t in declared}
    assert {"worker_start", "worker_probe", "worker_terminate", "diffusers_generate", "comfyui_submit_prompt"}.issubset(
        declared_names
    )

    # Undeclared tool rejected cleanly as ToolResult(ERROR, INVALID_INPUT)
    res_bad = dispatcher.dispatch(ToolCall(tool="hack_gpu_directly", args={}))
    assert res_bad.status == ToolStatus.ERROR
    assert res_bad.error is not None and res_bad.error.code == ErrorCode.INVALID_INPUT

    # worker_start without pre-built uv env returns MISSING_RESOURCE (never installs at runtime)
    res_start = dispatcher.dispatch(
        ToolCall(
            tool="worker_start",
            args={
                "backend_id": "diffusers",
                "env_profile_id": "diffusers-base",
                "device_id": "cuda:0",
                "worker_config_hash": "wcfg_x",
            },
        )
    )
    assert res_start.status == ToolStatus.ERROR
    assert res_start.error is not None and res_start.error.code == ErrorCode.MISSING_RESOURCE

    # Control-plane host must NEVER have imported torch or diffusers
    assert "torch" not in sys.modules
    assert "diffusers" not in sys.modules


def test_diffusers_worker_in_process_handoff_survives_release_and_drops_cleanly(tmp_path: Path) -> None:
    """Real DiffusersWorkerState HTTP test:
    load A -> generate A (in_process, zero disk write) -> release A (keeps handle) ->
    load B -> generate B (consumes handle object directly, writes artifact) -> drop_handles."""
    from PIL import Image

    from backends.diffusers import tools as diff_tools
    from backends.diffusers import worker_entry

    produced_img_ref: list[Image.Image] = []
    received_img_ref: list[Image.Image] = []

    class _FakeOut:
        def __init__(self, img: Image.Image) -> None:
            self.images = [img]

    class _PipeA:
        def __call__(self, **kwargs: Any) -> _FakeOut:
            img = Image.new("RGB", (int(kwargs.get("width", 64)), int(kwargs.get("height", 64))), (10, 20, 30))
            produced_img_ref.append(img)
            return _FakeOut(img)

    class _PipeB:
        def __call__(self, **kwargs: Any) -> _FakeOut:
            inp = kwargs.get("image")
            assert isinstance(inp, Image.Image), f"Expected in-process PIL.Image, got {type(inp)}"
            received_img_ref.append(inp)
            return _FakeOut(Image.new("RGB", (inp.size[0], inp.size[1]), (200, 210, 220)))

    def _loader(model_path: str, _cfg: str | None, _cls: str, _opts: dict[str, Any]) -> tuple[Any, Any]:
        return (_PipeA() if "model_a" in model_path else _PipeB()), None

    state = worker_entry.DiffusersWorkerState(pipeline_loader=_loader)
    server = worker_entry.create_server(host="127.0.0.1", port=0, state=state)
    host, port = server.server_address[:2]
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    srv_thread.start()

    try:
        adapter = diff_tools.DiffusersAdapter()
        worker = ManagedWorker(
            worker_id="wrk_inproc_1",
            backend_id="diffusers",
            env_profile_id="diffusers-base",
            device_id="cuda:0",
            worker_config_hash="wcfg_inproc",
            pid=9999,
            endpoint=f"http://{host}:{port}",
            process=None,
        )

        # 1. Load model A and generate purely in_process (zero disk output)
        adapter.execute(
            ToolCall(
                tool="diffusers_load",
                worker_id=worker.worker_id,
                args={"model_path": "model_a", "pipeline_cls": "PipeA", "instance_fingerprint": "fp_a"},
            ),
            worker,
        )
        dir_a = tmp_path / "step_a"
        res_a = adapter.execute(
            ToolCall(
                tool="diffusers_generate",
                worker_id=worker.worker_id,
                args={
                    "instance_fingerprint": "fp_a",
                    "request_params": {"prompt": "a", "width": 64, "height": 64, "seed": 1},
                    "output_dir": str(dir_a),
                    "output_port": "image",
                    "output_delivery": {"image": "in_process"},
                },
            ),
            worker,
        )
        assert res_a["outputs"] == {}
        assert not dir_a.exists()  # Zero disk files written for pure in_process port
        hdl_info = res_a["inproc_handles"]["image"]
        hid = hdl_info["handle_id"]
        assert hdl_info["metadata"]["width"] == 64 and hdl_info["metadata"]["height"] == 64

        # 2. diffusers_release drops pipe A ONLY, keeping handle alive for cross-model handoff
        rel = adapter.execute(ToolCall(tool="diffusers_release", worker_id=worker.worker_id, args={}), worker)
        assert rel["released"] is True
        assert hid in state._handles

        # 3. Load model B in the SAME process and consume handle directly (same PIL object identity!)
        adapter.execute(
            ToolCall(
                tool="diffusers_load",
                worker_id=worker.worker_id,
                args={"model_path": "model_b", "pipeline_cls": "PipeB", "instance_fingerprint": "fp_b"},
            ),
            worker,
        )
        dir_b = tmp_path / "step_b"
        res_b = adapter.execute(
            ToolCall(
                tool="diffusers_generate",
                worker_id=worker.worker_id,
                args={
                    "instance_fingerprint": "fp_b",
                    "request_params": {"prompt": "b", "seed": 2},
                    "output_dir": str(dir_b),
                    "output_port": "image",
                    "output_delivery": {"image": "artifact"},
                    "input_handles": {"image": hid},
                },
            ),
            worker,
        )
        assert len(received_img_ref) == 1
        assert received_img_ref[0] is produced_img_ref[0]  # Exact zero-copy in-process object identity
        assert Path(res_b["outputs"]["image"]).is_file()

        # 4. Drop handle cleanly and confirm subsequent lookup fails
        drop = adapter.execute(
            ToolCall(tool="diffusers_drop_handles", worker_id=worker.worker_id, args={"handle_ids": [hid]}),
            worker,
        )
        assert drop["dropped_count"] == 1
        assert hid not in state._handles
    finally:
        server.shutdown()
        server.server_close()

