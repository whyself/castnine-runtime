"""Standalone managed Diffusers worker subprocess server.

Runs inside an isolated uv virtual environment and never imports the control
plane. Exposes a local loopback HTTP API so concurrent /cancel and /probe
requests are handled immediately while /generate runs in a worker thread.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str | None) -> Any:
    mapping = {
        "bf16": getattr(torch_mod, "bfloat16", None),
        "bfloat16": getattr(torch_mod, "bfloat16", None),
        "fp16": getattr(torch_mod, "float16", None),
        "float16": getattr(torch_mod, "float16", None),
        "fp32": getattr(torch_mod, "float32", None),
        "float32": getattr(torch_mod, "float32", None),
    }
    key = (dtype_name or "fp16").lower()
    if key not in mapping or mapping[key] is None:
        raise ValueError(f"Unsupported torch_dtype: {dtype_name!r}")
    return mapping[key]


def _default_pipeline_loader(
    model_path: str,
    config_dir: str | None,
    pipeline_cls_name: str,
    init_options: dict[str, Any],
) -> tuple[Any, Any]:
    import diffusers  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    pipe_cls = getattr(diffusers, pipeline_cls_name, None)
    if pipe_cls is None:
        raise ValueError(f"Unknown diffusers pipeline class: {pipeline_cls_name!r}")

    dtype = _resolve_torch_dtype(torch, init_options.get("torch_dtype", "fp16"))
    variant = init_options.get("variant")
    path = Path(model_path)

    if path.is_file():
        kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "local_files_only": True,
        }
        if config_dir:
            kwargs["config"] = str(config_dir)
        pipe = pipe_cls.from_single_file(str(path), **kwargs)
    else:
        kwargs = {
            "torch_dtype": dtype,
            "local_files_only": True,
        }
        if variant:
            kwargs["variant"] = variant
        pipe = pipe_cls.from_pretrained(str(path), **kwargs)

    # Optional scheduler override (e.g. EulerAncestralDiscreteScheduler with timestep_spacing=trailing for SDXL-Turbo).
    scheduler_cls_name = init_options.get("scheduler_cls")
    if scheduler_cls_name and getattr(pipe, "scheduler", None) is not None:
        sched_cls = getattr(diffusers, str(scheduler_cls_name), None)
        if sched_cls is None:
            raise ValueError(f"Unknown diffusers scheduler class: {scheduler_cls_name!r}")
        sched_cfg = dict(init_options.get("scheduler_config") or {})
        pipe.scheduler = sched_cls.from_config(pipe.scheduler.config, **sched_cfg)

    # Refuse silent CPU fallback when CUDA is requested (default for GPU workers).
    target_device = str(init_options.get("device") or "cuda").lower()
    if target_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested for Diffusers worker but torch.cuda.is_available() is False; "
            "refusing silent CPU fallback."
        )

    # Apply offload BEFORE moving to CUDA: never call .to("cuda") before cpu_offload.
    cpu_offload = str(init_options.get("cpu_offload") or "none").lower()
    if cpu_offload == "model":
        pipe.enable_model_cpu_offload()
    elif cpu_offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif cpu_offload == "none":
        if target_device.startswith("cuda"):
            pipe = pipe.to("cuda")
    else:
        raise ValueError(f"Unsupported cpu_offload mode: {cpu_offload!r}")

    vae = getattr(pipe, "vae", None)
    if init_options.get("vae_tiling") and vae is not None and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if init_options.get("vae_slicing") and vae is not None and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if init_options.get("attention_slicing") and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    return pipe, torch


def _is_oom_error(exc: BaseException, torch_mod: Any | None) -> bool:
    oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _clear_cuda_cache(torch_mod: Any | None) -> None:
    gc.collect()
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and getattr(cuda, "is_available", lambda: False)():
        try:
            cuda.empty_cache()
        except Exception:
            pass
        ipc_collect = getattr(cuda, "ipc_collect", None)
        if callable(ipc_collect):
            try:
                ipc_collect()
            except Exception:
                pass


def _supports_callback_on_step_end(pipe: Any) -> bool:
    try:
        sig = inspect.signature(pipe.__call__)
    except (TypeError, ValueError):
        return False
    return "callback_on_step_end" in sig.parameters


class DiffusersWorkerState:
    """Thread-safe runtime state for a single managed Diffusers worker."""

    def __init__(
        self,
        pipeline_loader: Callable[
            [str, str | None, str, dict[str, Any]], tuple[Any, Any]
        ]
        | None = None,
    ) -> None:
        self._pipeline_loader = pipeline_loader or _default_pipeline_loader
        self._exec_lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._start_time = time.monotonic()

        self.pipe: Any = None
        self._torch: Any = None
        self.loaded_fingerprint: str | None = None
        # Volatile in-process handoff store (intentionally survives diffusers_release for cross-model handoff).
        self._handles: dict[str, Any] = {}
        self._handles_lock = threading.Lock()

        self._active_call_id: str | None = None
        self._cancel_event: threading.Event | None = None
        self._current_cooperative: bool = False

    def probe(self) -> dict[str, Any]:
        with self._cancel_lock:
            busy = self._active_call_id is not None
        return {
            "alive": True,
            "healthy": True,
            "pid": os.getpid(),
            "loaded_fingerprint": self.loaded_fingerprint,
            "busy": busy,
            "uptime_sec": round(time.monotonic() - self._start_time, 3),
        }

    def load(self, payload: dict[str, Any]) -> dict[str, Any]:
        instance_fingerprint = str(payload["instance_fingerprint"])
        model_path = str(payload["model_path"])
        config_dir = payload.get("config_dir")
        pipeline_cls = str(payload.get("pipeline_cls") or "DiffusionPipeline")
        init_options = dict(payload.get("init_options") or {})
        if payload.get("scheduler_cls") and "scheduler_cls" not in init_options:
            init_options["scheduler_cls"] = payload["scheduler_cls"]
        if payload.get("scheduler_config") and "scheduler_config" not in init_options:
            init_options["scheduler_config"] = payload["scheduler_config"]

        with self._exec_lock:
            if self.pipe is not None and self.loaded_fingerprint == instance_fingerprint:
                return {
                    "loaded_fingerprint": self.loaded_fingerprint,
                    "load_ms": 0,
                    "reused": True,
                }

            if self.pipe is not None:
                self._release_locked()

            t0 = time.monotonic()
            pipe, torch_mod = self._pipeline_loader(
                model_path,
                str(config_dir) if config_dir else None,
                pipeline_cls,
                init_options,
            )
            load_ms = int((time.monotonic() - t0) * 1000)
            self.pipe = pipe
            self._torch = torch_mod
            self.loaded_fingerprint = instance_fingerprint
            return {
                "loaded_fingerprint": self.loaded_fingerprint,
                "load_ms": load_ms,
                "reused": False,
            }

    def _release_locked(self) -> str | None:
        cleared = self.loaded_fingerprint
        pipe = self.pipe
        self.pipe = None
        self.loaded_fingerprint = None
        del pipe
        _clear_cuda_cache(self._torch)
        return cleared

    def release(self) -> dict[str, Any]:
        with self._exec_lock:
            cleared = self._release_locked()
            return {
                "released": True,
                "cleared_fingerprint": cleared,
            }

    def drop_handles(self, handle_ids: list[str]) -> dict[str, Any]:
        dropped = 0
        with self._handles_lock:
            for hid in handle_ids:
                if hid in self._handles:
                    del self._handles[hid]
                    dropped += 1
        if dropped > 0:
            _clear_cuda_cache(self._torch)
        return {"dropped_count": dropped}

    def cancel(self, call_id: str | None) -> dict[str, Any]:
        with self._cancel_lock:
            if self._active_call_id is None:
                return {"accepted": False, "cooperative": False}
            if call_id and call_id != self._active_call_id:
                return {"accepted": False, "cooperative": False}
            if self._cancel_event is not None:
                self._cancel_event.set()
            cooperative = self._current_cooperative
            pipe = self.pipe
            if pipe is not None and cooperative:
                try:
                    pipe._interrupt = True
                except Exception:
                    pass
            return {"accepted": True, "cooperative": cooperative}

    def generate(
        self,
        payload: dict[str, Any],
        emit_progress: Callable[[int, int, str], None],
    ) -> dict[str, Any]:
        call_id = str(payload.get("call_id") or "")
        expected_fp = str(payload["instance_fingerprint"])
        request_params = dict(payload.get("request_params") or {})
        output_dir = Path(str(payload["output_dir"]))
        output_port = str(payload.get("output_port") or "image")
        output_delivery_map = dict(payload.get("output_delivery") or {})
        input_handles = dict(payload.get("input_handles") or {})
        port_delivery = str(output_delivery_map.get(output_port) or "artifact")

        with self._exec_lock:
            if self.pipe is None or self.loaded_fingerprint != expected_fp:
                raise RuntimeError(
                    f"Pipeline fingerprint mismatch: expected={expected_fp!r}, "
                    f"loaded={self.loaded_fingerprint!r}"
                )

            pipe = self.pipe
            torch_mod = self._torch
            cooperative = _supports_callback_on_step_end(pipe)
            cancel_event = threading.Event()
            with self._cancel_lock:
                self._active_call_id = call_id or "active"
                self._cancel_event = cancel_event
                self._current_cooperative = cooperative

            steps_completed = 0
            total_steps = int(request_params.get("num_inference_steps") or 1)
            t0 = time.monotonic()

            try:
                if hasattr(pipe, "_interrupt"):
                    pipe._interrupt = False

                call_kwargs = self._build_call_kwargs(request_params, torch_mod, input_handles=input_handles)
                if cooperative:
                    def _on_step_end(
                        pipe_obj: Any,
                        step_index: int,
                        _timestep: Any,
                        callback_kwargs: dict[str, Any],
                    ) -> dict[str, Any]:
                        nonlocal steps_completed
                        steps_completed = int(step_index) + 1
                        emit_progress(
                            steps_completed,
                            total_steps,
                            f"step {steps_completed}/{total_steps}",
                        )
                        if cancel_event.is_set():
                            pipe_obj._interrupt = True
                        return callback_kwargs

                    call_kwargs["callback_on_step_end"] = _on_step_end

                # Honour pre-start cancel before invoking pipeline.
                if cancel_event.is_set():
                    raise _CooperativeCancelError(steps_completed)

                result = pipe(**call_kwargs)

                # Never publish or write files if cancelled during or before completion.
                if cancel_event.is_set() or bool(getattr(pipe, "_interrupt", False)):
                    raise _CooperativeCancelError(steps_completed)

                infer_ms = int((time.monotonic() - t0) * 1000)
                if not cooperative and steps_completed == 0:
                    steps_completed = total_steps

                images = getattr(result, "images", None)
                if not images:
                    raise RuntimeError("Diffusers pipeline returned no images")

                out_obj = images[0]
                outputs: dict[str, str] = {}
                inproc_handles: dict[str, dict[str, Any]] = {}

                if port_delivery in ("artifact", "both"):
                    output_dir.mkdir(parents=True, exist_ok=True)
                    out_path = output_dir / f"{output_port}.png"
                    out_obj.save(out_path)
                    outputs[output_port] = str(out_path)

                if port_delivery in ("in_process", "both"):
                    handle_id = f"hdl_{uuid.uuid4().hex[:12]}"
                    with self._handles_lock:
                        self._handles[handle_id] = out_obj
                    meta: dict[str, Any] = {}
                    if hasattr(out_obj, "size") and isinstance(out_obj.size, tuple) and len(out_obj.size) == 2:
                        w, h = int(out_obj.size[0]), int(out_obj.size[1])
                        mode = str(getattr(out_obj, "mode", "RGB"))
                        meta = {
                            "width": w,
                            "height": h,
                            "channels": len(mode),
                            "color_space": mode,
                        }
                        kind = "image"
                        device = "cpu"
                    elif hasattr(out_obj, "shape") and hasattr(out_obj, "dtype"):
                        meta = {
                            "shape": [int(d) for d in out_obj.shape],
                            "dtype": str(out_obj.dtype).replace("torch.", ""),
                        }
                        kind = "tensor"
                        device = str(getattr(out_obj, "device", "cpu"))
                    else:
                        kind = "image"
                        device = "cpu"
                    inproc_handles[output_port] = {
                        "handle_id": handle_id,
                        "kind": kind,
                        "device": device,
                        "metadata": meta,
                    }

                return {
                    "outputs": outputs,
                    "inproc_handles": inproc_handles,
                    "infer_ms": infer_ms,
                    "steps_completed": steps_completed,
                }
            finally:
                if hasattr(pipe, "_interrupt"):
                    try:
                        pipe._interrupt = False
                    except Exception:
                        pass
                with self._cancel_lock:
                    self._active_call_id = None
                    self._cancel_event = None
                    self._current_cooperative = False

    def _build_call_kwargs(
        self,
        request_params: dict[str, Any],
        torch_mod: Any,
        *,
        input_handles: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        allowed_passthrough = (
            "prompt",
            "negative_prompt",
            "num_inference_steps",
            "guidance_scale",
            "width",
            "height",
            "strength",
        )
        for key in allowed_passthrough:
            if key in request_params and request_params[key] is not None:
                kwargs[key] = request_params[key]

        # Prefer volatile in-process handoff objects over disk image paths (zero disk decode).
        resolved_ports: set[str] = set()
        if input_handles:
            with self._handles_lock:
                for port_name, handle_id in input_handles.items():
                    if handle_id not in self._handles:
                        raise RuntimeError(
                            f"In-process handle {handle_id!r} for port {port_name!r} not found in worker store."
                        )
                    kwargs[port_name] = self._handles[handle_id]
                    resolved_ports.add(port_name)

        image_path = request_params.get("image_path")
        if image_path and "image" not in resolved_ports:
            from PIL import Image  # type: ignore[import-not-found]

            with Image.open(image_path) as img:
                kwargs["image"] = img.convert("RGB")

        if "seed" in request_params and request_params["seed"] is not None:
            seed = int(request_params["seed"])
            # Fresh CPU generator per call to prevent state leakage across hot-reused calls.
            generator_cls = getattr(torch_mod, "Generator", None)
            if generator_cls is not None:
                kwargs["generator"] = generator_cls(device="cpu").manual_seed(seed)
            else:
                kwargs["seed"] = seed

        return kwargs


class _CooperativeCancelError(Exception):
    def __init__(self, steps_completed: int) -> None:
        super().__init__("Generation cancelled cooperatively")
        self.steps_completed = steps_completed


def create_server(
    host: str = "127.0.0.1",
    port: int = 0,
    state: DiffusersWorkerState | None = None,
) -> ThreadingHTTPServer:
    worker_state = state or DiffusersWorkerState()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence default stderr access logs to keep subprocess output clean.
            return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            self.wfile.flush()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/probe":
                self._send_json(HTTPStatus.OK, worker_state.probe())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                payload = self._read_json()
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"code": "INVALID_INPUT", "message": f"Malformed JSON: {exc}", "retryable": False},
                )
                return

            if self.path == "/load":
                try:
                    result = worker_state.load(payload)
                except Exception as exc:
                    is_oom = _is_oom_error(exc, worker_state._torch)
                    if is_oom:
                        _clear_cuda_cache(worker_state._torch)
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {
                            "code": "OUT_OF_MEMORY" if is_oom else "BACKEND_FAILED",
                            "message": str(exc),
                            "retryable": True,
                        },
                    )
                    return
                self._send_json(HTTPStatus.OK, {"result": result})
                return

            if self.path == "/cancel":
                result = worker_state.cancel(payload.get("call_id"))
                self._send_json(HTTPStatus.OK, {"result": result})
                return

            if self.path == "/release":
                try:
                    result = worker_state.release()
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"code": "BACKEND_FAILED", "message": str(exc), "retryable": True},
                    )
                    return
                self._send_json(HTTPStatus.OK, {"result": result})
                return

            if self.path == "/drop_handles":
                try:
                    raw_ids = payload.get("handle_ids") or []
                    handle_ids = [str(h) for h in raw_ids] if isinstance(raw_ids, list) else []
                    result = worker_state.drop_handles(handle_ids)
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"code": "BACKEND_FAILED", "message": str(exc), "retryable": True},
                    )
                    return
                self._send_json(HTTPStatus.OK, {"result": result})
                return

            if self.path == "/generate":
                self._handle_generate(payload)
                return

            if self.path == "/shutdown":
                self._send_json(HTTPStatus.OK, {"shutting_down": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})

        def _handle_generate(self, payload: dict[str, Any]) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            write_lock = threading.Lock()

            def _write_line(obj: dict[str, Any]) -> None:
                data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
                with write_lock:
                    try:
                        self.wfile.write(data)
                        self.wfile.flush()
                    except OSError:
                        pass

            def _emit_progress(current: int, total: int, message: str) -> None:
                _write_line(
                    {
                        "type": "progress",
                        "current": current,
                        "total": total,
                        "message": message,
                    }
                )

            try:
                result = worker_state.generate(payload, _emit_progress)
            except _CooperativeCancelError as exc:
                _write_line(
                    {
                        "type": "error",
                        "code": "CANCELLED",
                        "message": "Generation cancelled cooperatively",
                        "retryable": True,
                        "details": {
                            "cooperative": True,
                            "steps_completed": exc.steps_completed,
                        },
                    }
                )
            except Exception as exc:
                is_oom = _is_oom_error(exc, worker_state._torch)
                if is_oom:
                    _clear_cuda_cache(worker_state._torch)
                _write_line(
                    {
                        "type": "error",
                        "code": "OUT_OF_MEMORY" if is_oom else "BACKEND_FAILED",
                        "message": str(exc),
                        "retryable": True,
                        "details": {},
                    }
                )
            else:
                _write_line({"type": "result", "result": result})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="Managed Diffusers worker process.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    actual_host, actual_port = server.server_address[:2]
    ready_line = json.dumps(
        {
            "ready": True,
            "host": actual_host,
            "port": actual_port,
            "pid": os.getpid(),
        }
    )
    print(ready_line, flush=True)

    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
