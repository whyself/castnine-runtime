"""Unified ToolCall/ToolResult dispatcher and backend adapter loader."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode, ErrorPayload
from cast_runtime.models import ToolCall, ToolResult, ToolStatus, utc_now_iso
from cast_runtime.workers.base import BackendAdapter, ProgressCallback, load_backend_manifest
from cast_runtime.workers.process_manager import ProcessManager

PROCESS_TOOLS: frozenset[str] = frozenset({"worker_start", "worker_probe", "worker_terminate"})


def load_adapter_from_file(backend_id: str, tools_path: Path) -> BackendAdapter | None:
    if not tools_path.is_file():
        return None
    module_name = f"cast_backend_{backend_id}_tools"
    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, str(tools_path))
        if spec is None or spec.loader is None:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"Unable to load adapter module from {tools_path}",
            )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

    factory = getattr(module, "create_adapter", None)
    if callable(factory):
        adapter = factory()
        if not isinstance(adapter, BackendAdapter):
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"Adapter factory in {tools_path} did not return a BackendAdapter.",
            )
        return adapter
    return None


class ToolDispatcher:
    """Validates and dispatches process and native backend atomic tool calls."""

    def __init__(
        self,
        config: RuntimeConfig,
        process_manager: ProcessManager | None = None,
        adapters: dict[str, BackendAdapter] | None = None,
        autoload: bool = True,
    ) -> None:
        self.config = config
        self.process_manager = process_manager or ProcessManager(config)
        self._manifests: dict[str, dict[str, Any]] = {}
        self._adapters: dict[str, BackendAdapter] = {}
        self._tool_to_backend: dict[str, str] = {}

        if autoload:
            self.reload_backends()

        if adapters:
            for adapter in adapters.values():
                self.register_adapter(adapter)

    def reload_backends(self) -> None:
        self._manifests.clear()
        self._tool_to_backend.clear()
        backends_dir = self.config.backends_dir
        if not backends_dir.is_dir():
            return

        for backend_dir in sorted(backends_dir.iterdir()):
            if not backend_dir.is_dir():
                continue
            manifest_path = backend_dir / "backend.yaml"
            if not manifest_path.is_file():
                continue
            manifest = load_backend_manifest(manifest_path)
            backend_id = str(manifest["backend_id"])
            self._manifests[backend_id] = manifest
            tools_map = manifest.get("tools") or {}
            if isinstance(tools_map, dict):
                for tool_name in tools_map:
                    self._tool_to_backend[str(tool_name)] = backend_id

            tools_path = backend_dir / "tools.py"
            if tools_path.is_file():
                adapter = load_adapter_from_file(backend_id, tools_path)
                if adapter is not None:
                    self._adapters[backend_id] = adapter

    def register_adapter(self, adapter: BackendAdapter) -> None:
        self._adapters[adapter.backend_id] = adapter
        for tool_name in adapter.supported_tools():
            self._tool_to_backend[tool_name] = adapter.backend_id

    def get_adapter(self, backend_id: str) -> BackendAdapter | None:
        return self._adapters.get(backend_id)

    def get_backend_manifest(self, backend_id: str) -> dict[str, Any] | None:
        return self._manifests.get(backend_id)

    def list_backend_manifests(self) -> dict[str, dict[str, Any]]:
        return dict(self._manifests)

    def is_tool_declared(self, tool_name: str, backend_id: str | None = None) -> bool:
        if tool_name in PROCESS_TOOLS:
            return True
        owner = self._tool_to_backend.get(tool_name)
        if owner is None:
            return False
        return backend_id is None or owner == backend_id

    def get_tool_owner_backend(self, tool_name: str) -> str | None:
        """Return the owning backend_id for a declared backend tool, or None for process/unknown tools."""
        if tool_name in PROCESS_TOOLS:
            return None
        return self._tool_to_backend.get(tool_name)

    def list_declared_tools(self) -> list[dict[str, Any]]:
        """Return structured metadata for all process and declared backend tools."""
        declared: list[dict[str, Any]] = [
            {
                "name": "worker_start",
                "backend_id": None,
                "concurrent": False,
                "description": "Start a managed isolated worker subprocess.",
            },
            {
                "name": "worker_probe",
                "backend_id": None,
                "concurrent": True,
                "description": "Probe managed worker liveness, health, and loaded fingerprint.",
            },
            {
                "name": "worker_terminate",
                "backend_id": None,
                "concurrent": True,
                "description": "Terminate a managed worker process tree and verify exit.",
            },
        ]
        for backend_id in sorted(self._manifests):
            manifest = self._manifests[backend_id]
            tools_map = manifest.get("tools") or {}
            if not isinstance(tools_map, dict):
                continue
            adapter = self._adapters.get(backend_id)
            adapter_concurrent = adapter.concurrent_tools() if adapter is not None else set()
            for tool_name, spec in tools_map.items():
                meta = spec if isinstance(spec, dict) else {}
                declared.append(
                    {
                        "name": str(tool_name),
                        "backend_id": backend_id,
                        "concurrent": bool(meta.get("concurrent")) or (str(tool_name) in adapter_concurrent),
                        "description": str(meta.get("description") or ""),
                        "args": dict(meta.get("args") or {}),
                        "returns": list(meta.get("returns") or []),
                    }
                )
        return declared

    def _validate_declared_args(self, backend_id: str, tool_name: str, args: dict[str, Any]) -> None:
        manifest = self._manifests.get(backend_id)
        if not manifest:
            return
        tools_map = manifest.get("tools") or {}
        schema = tools_map.get(tool_name)
        if not isinstance(schema, dict):
            return
        arg_specs = schema.get("args") or {}
        if not isinstance(arg_specs, dict):
            return
        missing = [
            name
            for name, spec in arg_specs.items()
            if isinstance(spec, dict) and spec.get("required") and name not in args
        ]
        if missing:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Tool {tool_name!r} missing required args: {', '.join(missing)}",
                details={"tool": tool_name, "missing_args": missing},
            )

    def _dispatch_process_tool(self, call: ToolCall) -> tuple[dict[str, Any], str | None]:
        args = call.args
        if call.tool == "worker_start":
            required = ("backend_id", "env_profile_id", "device_id", "worker_config_hash")
            missing = [k for k in required if not args.get(k)]
            if missing:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"worker_start missing required args: {', '.join(missing)}",
                    details={"missing_args": missing},
                )
            result = self.process_manager.worker_start(
                backend_id=str(args["backend_id"]),
                env_profile_id=str(args["env_profile_id"]),
                device_id=str(args["device_id"]),
                worker_config_hash=str(args["worker_config_hash"]),
                launch_args=args.get("launch_args"),
                timeout_sec=min(float(call.timeout_sec), 180.0),
            )
            return result, result.get("worker_id")

        worker_id = call.worker_id or (str(args["worker_id"]) if args.get("worker_id") else None)
        if not worker_id:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"{call.tool} requires worker_id.",
                details={"tool": call.tool},
            )

        if call.tool == "worker_probe":
            result = self.process_manager.worker_probe(
                worker_id,
                timeout_sec=min(float(call.timeout_sec), 10.0),
            )
            return result, worker_id

        if call.tool == "worker_terminate":
            grace_sec = float(args.get("grace_sec", 5.0))
            result = self.process_manager.worker_terminate(worker_id, grace_sec=grace_sec)
            return result, worker_id

        raise CastError(ErrorCode.INVALID_INPUT, f"Unknown process tool: {call.tool!r}")

    def dispatch(
        self,
        call: ToolCall,
        on_progress: ProgressCallback | None = None,
    ) -> ToolResult:
        t0 = time.monotonic()
        worker_id = call.worker_id

        try:
            if call.tool in PROCESS_TOOLS:
                result, resolved_wid = self._dispatch_process_tool(call)
                return ToolResult(
                    call_id=call.call_id,
                    tool=call.tool,
                    worker_id=resolved_wid,
                    status=ToolStatus.OK,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                    result=result,
                )

            backend_id = self._tool_to_backend.get(call.tool)
            if backend_id is None:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Undeclared tool call rejected: {call.tool!r}",
                    step_id=call.step_id,
                    details={"tool": call.tool},
                )

            adapter = self._adapters.get(backend_id)
            if adapter is None or call.tool not in adapter.supported_tools():
                raise CastError(
                    ErrorCode.BACKEND_FAILED,
                    f"Backend {backend_id!r} adapter is not implemented for tool {call.tool!r}.",
                    step_id=call.step_id,
                    details={"backend_id": backend_id, "tool": call.tool},
                )

            if not worker_id:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Tool {call.tool!r} requires a target worker_id.",
                    step_id=call.step_id,
                    details={"tool": call.tool},
                )

            worker = self.process_manager.get_worker(worker_id)
            if worker.backend_id != backend_id:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Worker {worker_id!r} belongs to backend {worker.backend_id!r}, "
                    f"cannot invoke {backend_id!r} tool {call.tool!r}.",
                    step_id=call.step_id,
                )
            if not worker.is_process_alive():
                raise CastError(
                    ErrorCode.BACKEND_FAILED,
                    f"Target worker {worker_id!r} is no longer alive.",
                    step_id=call.step_id,
                    details={"worker_id": worker_id},
                )

            self._validate_declared_args(backend_id, call.tool, call.args)

            is_concurrent = call.tool in adapter.concurrent_tools()
            if not is_concurrent:
                self.process_manager.set_worker_state(worker_id, "busy")

            try:
                result = adapter.execute(call, worker, on_progress=on_progress)
            finally:
                if not is_concurrent:
                    if worker.is_process_alive() and worker.state == "busy":
                        self.process_manager.set_worker_state(worker_id, "idle")

            worker.last_active_at = utc_now_iso()
            if isinstance(result, dict):
                if "loaded_fingerprint" in result and result["loaded_fingerprint"]:
                    self.process_manager.set_loaded_fingerprint(
                        worker_id, str(result["loaded_fingerprint"])
                    )
                elif result.get("released") is True and "cleared_fingerprint" in result:
                    self.process_manager.set_loaded_fingerprint(worker_id, None)

            return ToolResult(
                call_id=call.call_id,
                tool=call.tool,
                worker_id=worker_id,
                status=ToolStatus.OK,
                duration_ms=int((time.monotonic() - t0) * 1000),
                result=result,
            )

        except CastError as exc:
            payload = exc.to_payload()
            if payload.step_id is None and call.step_id is not None:
                payload.step_id = call.step_id
            return ToolResult(
                call_id=call.call_id,
                tool=call.tool,
                worker_id=worker_id,
                status=ToolStatus.ERROR,
                duration_ms=int((time.monotonic() - t0) * 1000),
                error=payload,
            )
        except Exception as exc:
            return ToolResult(
                call_id=call.call_id,
                tool=call.tool,
                worker_id=worker_id,
                status=ToolStatus.ERROR,
                duration_ms=int((time.monotonic() - t0) * 1000),
                error=ErrorPayload(
                    code=ErrorCode.BACKEND_FAILED,
                    step_id=call.step_id,
                    message=str(exc),
                    retryable=True,
                    details={"exception_type": type(exc).__name__},
                ),
            )
