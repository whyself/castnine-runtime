"""Host-side zero-invasion ComfyUI HTTP/WebSocket tool adapter.

Communicates exclusively over official ComfyUI HTTP and WebSocket endpoints
against a managed exclusive-port subprocess. NEVER imports ComfyUI modules or
copies ComfyUI source code.
"""

from __future__ import annotations

import json
import mimetypes
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx

from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import ProgressEvent, ToolCall
from cast_runtime.workers.base import BackendAdapter, ManagedWorker, ProgressCallback

UUID_LOWER_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)

COMFYUI_TOOLS: frozenset[str] = frozenset(
    {
        "comfyui_check_ready",
        "comfyui_upload_asset",
        "comfyui_submit_prompt",
        "comfyui_await_prompt",
        "comfyui_fetch_outputs",
        "comfyui_free",
        "comfyui_interrupt",
    }
)


def _normalize_model_name(name: str) -> str:
    return name.replace("\\", "/").strip()


def _ws_url_from_http(endpoint: str, client_id: str) -> str:
    parsed = urlparse(endpoint)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    query = urlencode({"clientId": client_id})
    return f"{scheme}://{parsed.netloc}/ws?{query}"


def _default_ws_connect(url: str, open_timeout: float = 10.0) -> Any:
    from websockets.sync.client import connect

    return connect(url, open_timeout=open_timeout)


def _queue_contains_prompt(entries: list[Any], prompt_id: str) -> bool:
    for item in entries:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == prompt_id:
            return True
        if isinstance(item, dict) and str(item.get("prompt_id") or "") == prompt_id:
            return True
    return False


def _parse_history_entry(entry: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    status_obj = entry.get("status") or {}
    status_str = str(status_obj.get("status_str") or "").lower()
    completed = bool(status_obj.get("completed", False))
    messages = status_obj.get("messages") or []
    outputs = entry.get("outputs") or {}

    error_details: dict[str, Any] | None = None
    interrupted = False
    for msg in messages:
        if isinstance(msg, (list, tuple)) and len(msg) >= 1:
            msg_type = str(msg[0])
            msg_data = msg[1] if len(msg) >= 2 and isinstance(msg[1], dict) else {}
            if msg_type == "execution_interrupted":
                interrupted = True
            elif msg_type == "execution_error":
                error_details = dict(msg_data)

    if interrupted:
        return "interrupted", outputs, error_details
    if status_str == "error" or error_details is not None:
        return "failed", outputs, error_details
    if status_str == "success" or completed:
        return "succeeded", outputs, None
    return "running", outputs, None


def _select_output_item(
    node_output: dict[str, Any],
    field: str | None = None,
    index: int = 0,
) -> dict[str, Any] | None:
    if field:
        items = node_output.get(field)
        if isinstance(items, list) and len(items) > index:
            item = items[index]
            if isinstance(item, dict) and item.get("filename"):
                return item
        return None
    for key in ("images", "gifs", "videos", "audio", "files"):
        items = node_output.get(key)
        if isinstance(items, list) and len(items) > index:
            item = items[index]
            if isinstance(item, dict) and item.get("filename"):
                return item
    for value in node_output.values():
        if isinstance(value, list) and len(value) > index:
            item = value[index]
            if isinstance(item, dict) and item.get("filename"):
                return item
    return None


class ComfyUIAdapter(BackendAdapter):
    backend_id = "comfyui"

    def __init__(
        self,
        client_factory: Callable[[float], httpx.Client] | None = None,
        ws_connect: Callable[..., Any] | None = None,
    ) -> None:
        # Loopback HTTP only: avoid Windows SSL CA store enumeration & proxy interception.
        self._client_factory = client_factory or (
            lambda timeout: httpx.Client(timeout=timeout, trust_env=False, verify=False)
        )
        self._ws_connect = ws_connect or _default_ws_connect

    def supported_tools(self) -> set[str]:
        return set(COMFYUI_TOOLS)

    def concurrent_tools(self) -> set[str]:
        return {"comfyui_interrupt"}

    def execute(
        self,
        call: ToolCall,
        worker: ManagedWorker,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        if not worker.endpoint:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"ComfyUI worker {worker.worker_id!r} has no HTTP endpoint.",
                step_id=call.step_id,
            )
        endpoint = worker.endpoint.rstrip("/")

        if call.tool == "comfyui_check_ready":
            return self._check_ready(endpoint, call)
        if call.tool == "comfyui_upload_asset":
            return self._upload_asset(endpoint, call)
        if call.tool == "comfyui_submit_prompt":
            return self._submit_prompt(endpoint, call)
        if call.tool == "comfyui_await_prompt":
            return self._await_prompt(endpoint, call, on_progress)
        if call.tool == "comfyui_fetch_outputs":
            return self._fetch_outputs(endpoint, call)
        if call.tool == "comfyui_free":
            return self._free(endpoint, call)
        if call.tool == "comfyui_interrupt":
            return self._interrupt(endpoint, call)

        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Unsupported ComfyUI tool: {call.tool!r}",
            step_id=call.step_id,
        )

    def _check_ready(self, endpoint: str, call: ToolCall) -> dict[str, Any]:
        required_nodes = [str(n) for n in (call.args.get("required_nodes") or [])]
        required_models = dict(call.args.get("required_models") or {})
        timeout_sec = min(float(call.timeout_sec), 30.0)

        try:
            with self._client_factory(timeout_sec) as client:
                obj_resp = client.get(f"{endpoint}/object_info")
                obj_resp.raise_for_status()
                object_info = obj_resp.json()
                available_nodes = set(object_info.keys()) if isinstance(object_info, dict) else set()
                missing_nodes = [n for n in required_nodes if n not in available_nodes]

                missing_models: dict[str, list[str]] = {}
                for folder, expected_list in required_models.items():
                    if not expected_list:
                        continue
                    folder_resp = client.get(f"{endpoint}/models/{folder}")
                    if folder_resp.status_code == 200:
                        raw_models = folder_resp.json()
                        available_norm = {
                            _normalize_model_name(str(m))
                            for m in (raw_models if isinstance(raw_models, list) else [])
                        }
                    else:
                        available_norm = set()

                    folder_missing: list[str] = []
                    for model_name in expected_list:
                        norm = _normalize_model_name(str(model_name))
                        if norm not in available_norm:
                            folder_missing.append(str(model_name))
                    if folder_missing:
                        missing_models[str(folder)] = folder_missing

                stats_resp = client.get(f"{endpoint}/system_stats")
                stats_resp.raise_for_status()
                system_stats = stats_resp.json()
        except httpx.HTTPError as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"ComfyUI readiness probe failed: {exc}",
                step_id=call.step_id,
                retryable=True,
            ) from exc

        return {
            "ready": not missing_nodes and not missing_models,
            "missing_nodes": missing_nodes,
            "missing_models": missing_models,
            "system_stats": system_stats if isinstance(system_stats, dict) else {},
        }

    def _upload_asset(self, endpoint: str, call: ToolCall) -> dict[str, Any]:
        local_path = Path(str(call.args["local_path"]))
        if not local_path.is_file():
            raise CastError(
                ErrorCode.NOT_FOUND,
                f"Local asset not found for ComfyUI upload: {local_path}",
                step_id=call.step_id,
            )
        asset_type = str(call.args.get("asset_type") or "image").lower()
        if asset_type != "image":
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Unsupported ComfyUI upload asset_type: {asset_type!r}",
                step_id=call.step_id,
            )

        subfolder = str(call.args.get("subfolder") or "")
        overwrite = bool(call.args.get("overwrite", True))
        mime_type = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
        data_fields: dict[str, str] = {
            "type": "input",
            "overwrite": "true" if overwrite else "false",
        }
        if subfolder:
            data_fields["subfolder"] = subfolder

        timeout_sec = min(float(call.timeout_sec), 60.0)
        try:
            with self._client_factory(timeout_sec) as client:
                with local_path.open("rb") as fh:
                    resp = client.post(
                        f"{endpoint}/upload/image",
                        files={"image": (local_path.name, fh, mime_type)},
                        data=data_fields,
                    )
                resp.raise_for_status()
                body = resp.json()
        except httpx.HTTPError as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"ComfyUI upload failed for {local_path.name}: {exc}",
                step_id=call.step_id,
                retryable=True,
            ) from exc

        return {
            "remote_name": str(body.get("name") or local_path.name),
            "subfolder": str(body.get("subfolder") or ""),
            "type": str(body.get("type") or "input"),
        }

    def _submit_prompt(self, endpoint: str, call: ToolCall) -> dict[str, Any]:
        prompt_id = str(call.args["prompt_id"])
        if not UUID_LOWER_RE.match(prompt_id):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"comfyui_submit_prompt requires a pre-generated lowercase hyphenated UUID prompt_id, got {prompt_id!r}.",
                step_id=call.step_id,
            )
        workflow_api_json = call.args["workflow_api_json"]
        if not isinstance(workflow_api_json, dict):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                "workflow_api_json must be a JSON object.",
                step_id=call.step_id,
            )
        client_id = str(call.args["client_id"])
        payload = {
            "prompt": workflow_api_json,
            "client_id": client_id,
            "prompt_id": prompt_id,
        }

        timeout_sec = min(float(call.timeout_sec), 30.0)
        try:
            with self._client_factory(timeout_sec) as client:
                resp = client.post(f"{endpoint}/prompt", json=payload)
                body = resp.json() if resp.content else {}
        except httpx.HTTPError as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"ComfyUI POST /prompt failed: {exc}",
                step_id=call.step_id,
                retryable=True,
                details={"execution_uncertain": True, "prompt_id": prompt_id},
            ) from exc

        node_errors = body.get("node_errors") if isinstance(body, dict) else None
        if resp.status_code >= 400 or (isinstance(node_errors, dict) and len(node_errors) > 0):
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"ComfyUI rejected prompt {prompt_id} (HTTP {resp.status_code}).",
                step_id=call.step_id,
                retryable=False,
                details={
                    "http_status": resp.status_code,
                    "error": body.get("error") if isinstance(body, dict) else None,
                    "node_errors": node_errors or {},
                },
            )

        resolved_prompt_id = str(body.get("prompt_id") or prompt_id)
        return {
            "prompt_id": resolved_prompt_id,
            "external_job_id": resolved_prompt_id,
            "queue_number": body.get("number"),
        }

    def _reconcile_prompt_http(
        self,
        client: httpx.Client,
        endpoint: str,
        prompt_id: str,
    ) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
        hist_resp = client.get(f"{endpoint}/history/{prompt_id}")
        hist_ok = hist_resp.status_code == 200
        if hist_ok:
            hist_body = hist_resp.json()
            if isinstance(hist_body, dict) and prompt_id in hist_body:
                entry = hist_body[prompt_id]
                if isinstance(entry, dict):
                    return _parse_history_entry(entry)

        queue_resp = client.get(f"{endpoint}/queue")
        queue_ok = queue_resp.status_code == 200
        if queue_ok:
            q_body = queue_resp.json()
            if isinstance(q_body, dict):
                if _queue_contains_prompt(q_body.get("queue_running") or [], prompt_id):
                    return "running", {}, None
                if _queue_contains_prompt(q_body.get("queue_pending") or [], prompt_id):
                    return "pending", {}, None

        if not hist_ok and not queue_ok:
            return "unreachable", {}, None
        return "not_found", {}, None

    def _await_prompt(
        self,
        endpoint: str,
        call: ToolCall,
        on_progress: ProgressCallback | None,
    ) -> dict[str, Any]:
        prompt_id = str(call.args["prompt_id"])
        client_id = str(call.args["client_id"])
        timeout_sec = float(call.timeout_sec)
        deadline = time.monotonic() + max(1.0, timeout_sec)

        node_timings: dict[str, int] = {}
        active_node: str | None = None
        active_node_start: float | None = None

        def _finish_node() -> None:
            nonlocal active_node, active_node_start
            if active_node is not None and active_node_start is not None:
                elapsed_ms = int((time.monotonic() - active_node_start) * 1000)
                node_timings[active_node] = node_timings.get(active_node, 0) + elapsed_ms
            active_node = None
            active_node_start = None

        with self._client_factory(10.0) as http_client:
            # Reconcile first in case the prompt finished before WS connected.
            try:
                ext_status, outputs, err_details = self._reconcile_prompt_http(
                    http_client, endpoint, prompt_id
                )
            except httpx.HTTPError as exc:
                raise CastError(
                    ErrorCode.BACKEND_FAILED,
                    f"ComfyUI connection lost while reconciling prompt {prompt_id}: {exc}",
                    step_id=call.step_id,
                    retryable=True,
                    details={"execution_uncertain": True, "prompt_id": prompt_id},
                ) from exc
            if ext_status == "unreachable":
                raise CastError(
                    ErrorCode.BACKEND_FAILED,
                    f"ComfyUI /history and /queue endpoints were unavailable for prompt {prompt_id}.",
                    step_id=call.step_id,
                    retryable=True,
                    details={"execution_uncertain": True, "prompt_id": prompt_id},
                )
            if ext_status in ("succeeded", "failed", "interrupted"):
                return {
                    "external_status": ext_status,
                    "output_refs": outputs,
                    "node_timings": node_timings,
                    **({"error_details": err_details} if err_details else {}),
                }

            ws_url = _ws_url_from_http(endpoint, client_id)
            not_found_polls = 0

            while time.monotonic() < deadline:
                try:
                    with self._ws_connect(ws_url, open_timeout=min(10.0, max(1.0, deadline - time.monotonic()))) as ws:
                        # Re-check once after WS handshake to close the race window.
                        ext_status, outputs, err_details = self._reconcile_prompt_http(
                            http_client, endpoint, prompt_id
                        )
                        if ext_status in ("succeeded", "failed", "interrupted"):
                            _finish_node()
                            return {
                                "external_status": ext_status,
                                "output_refs": outputs,
                                "node_timings": node_timings,
                                **({"error_details": err_details} if err_details else {}),
                            }

                        while time.monotonic() < deadline:
                            remaining = max(0.2, min(2.0, deadline - time.monotonic()))
                            try:
                                raw_msg = ws.recv(timeout=remaining)
                            except TimeoutError:
                                ext_status, outputs, err_details = self._reconcile_prompt_http(
                                    http_client, endpoint, prompt_id
                                )
                                if ext_status in ("succeeded", "failed", "interrupted"):
                                    _finish_node()
                                    return {
                                        "external_status": ext_status,
                                        "output_refs": outputs,
                                        "node_timings": node_timings,
                                        **({"error_details": err_details} if err_details else {}),
                                    }
                                if ext_status == "not_found":
                                    not_found_polls += 1
                                    if not_found_polls >= 2:
                                        _finish_node()
                                        return {
                                            "external_status": "not_found",
                                            "output_refs": {},
                                            "node_timings": node_timings,
                                        }
                                else:
                                    not_found_polls = 0
                                continue

                            # Ignore binary preview frames (PREVIEW_IMAGE).
                            if isinstance(raw_msg, (bytes, bytearray)):
                                continue

                            try:
                                msg = json.loads(raw_msg)
                            except ValueError:
                                continue
                            if not isinstance(msg, dict):
                                continue

                            msg_type = str(msg.get("type") or "")
                            data = msg.get("data") if isinstance(msg.get("data"), dict) else {}
                            msg_prompt_id = data.get("prompt_id")

                            if msg_type == "progress":
                                if msg_prompt_id in (None, prompt_id) and on_progress is not None and call.run_id:
                                    on_progress(
                                        ProgressEvent(
                                            run_id=call.run_id,
                                            step_id=call.step_id,
                                            event_type="progress",
                                            current=data.get("value"),
                                            total=data.get("max"),
                                            message=f"node {data.get('node', '')}".strip(),
                                        )
                                    )
                            elif msg_type == "executing" and msg_prompt_id == prompt_id:
                                node_id = data.get("node")
                                _finish_node()
                                if node_id is None:
                                    # Prompt execution finished on WS; poll authoritative /history briefly so we
                                    # never fabricate `succeeded` while /history is still committing.
                                    settle_deadline = min(deadline, time.monotonic() + 3.0)
                                    ext_status, outputs, err_details = self._reconcile_prompt_http(
                                        http_client, endpoint, prompt_id
                                    )
                                    while (
                                        ext_status in ("running", "not_found")
                                        and time.monotonic() < settle_deadline
                                    ):
                                        time.sleep(0.15)
                                        ext_status, outputs, err_details = self._reconcile_prompt_http(
                                            http_client, endpoint, prompt_id
                                        )
                                    if ext_status == "unreachable":
                                        raise CastError(
                                            ErrorCode.BACKEND_FAILED,
                                            f"ComfyUI became unreachable while confirming prompt {prompt_id}.",
                                            step_id=call.step_id,
                                            retryable=True,
                                            details={"execution_uncertain": True, "prompt_id": prompt_id},
                                        )
                                    if ext_status in ("succeeded", "failed", "interrupted"):
                                        return {
                                            "external_status": ext_status,
                                            "output_refs": outputs,
                                            "node_timings": node_timings,
                                            **({"error_details": err_details} if err_details else {}),
                                        }
                                    continue
                                active_node = str(node_id)
                                active_node_start = time.monotonic()
                            elif msg_type == "execution_error" and msg_prompt_id == prompt_id:
                                _finish_node()
                                return {
                                    "external_status": "failed",
                                    "output_refs": {},
                                    "node_timings": node_timings,
                                    "error_details": dict(data),
                                }
                            elif msg_type == "execution_interrupted" and msg_prompt_id == prompt_id:
                                _finish_node()
                                return {
                                    "external_status": "interrupted",
                                    "output_refs": {},
                                    "node_timings": node_timings,
                                }
                except Exception:
                    # WS disconnected or unavailable: reconcile over HTTP /history + /queue.
                    try:
                        ext_status, outputs, err_details = self._reconcile_prompt_http(
                            http_client, endpoint, prompt_id
                        )
                    except httpx.HTTPError as exc:
                        raise CastError(
                            ErrorCode.BACKEND_FAILED,
                            f"ComfyUI connection lost while reconciling prompt {prompt_id}: {exc}",
                            step_id=call.step_id,
                            retryable=True,
                            details={"execution_uncertain": True, "prompt_id": prompt_id},
                        ) from exc

                    if ext_status == "unreachable":
                        raise CastError(
                            ErrorCode.BACKEND_FAILED,
                            f"ComfyUI /history and /queue unavailable while reconciling prompt {prompt_id}.",
                            step_id=call.step_id,
                            retryable=True,
                            details={"execution_uncertain": True, "prompt_id": prompt_id},
                        )
                    if ext_status in ("succeeded", "failed", "interrupted"):
                        _finish_node()
                        return {
                            "external_status": ext_status,
                            "output_refs": outputs,
                            "node_timings": node_timings,
                            **({"error_details": err_details} if err_details else {}),
                        }
                    if ext_status == "not_found":
                        not_found_polls += 1
                        if not_found_polls >= 2:
                            _finish_node()
                            return {
                                "external_status": "not_found",
                                "output_refs": {},
                                "node_timings": node_timings,
                            }
                    else:
                        not_found_polls = 0
                    time.sleep(0.5)

        raise CastError(
            ErrorCode.BACKEND_FAILED,
            f"Timed out awaiting ComfyUI prompt {prompt_id} after {timeout_sec}s.",
            step_id=call.step_id,
            retryable=True,
            details={
                "execution_uncertain": True,
                "prompt_id": prompt_id,
                "timeout_sec": timeout_sec,
            },
        )

    def _fetch_outputs(self, endpoint: str, call: ToolCall) -> dict[str, Any]:
        output_refs = call.args["output_refs"]
        port_mapping = call.args["port_mapping"]
        output_dir = Path(str(call.args["output_dir"]))
        if not isinstance(output_refs, dict) or not isinstance(port_mapping, dict):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                "comfyui_fetch_outputs requires dict output_refs and port_mapping.",
                step_id=call.step_id,
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        resolved_output_dir = output_dir.resolve()
        outputs: dict[str, str] = {}
        timeout_sec = min(float(call.timeout_sec), 120.0)

        try:
            with self._client_factory(timeout_sec) as client:
                for port_name, spec in port_mapping.items():
                    if isinstance(spec, str):
                        node_id = spec
                        field = None
                        index = 0
                    elif isinstance(spec, dict):
                        node_id = str(spec.get("node_id") or spec.get("node") or "")
                        field = spec.get("field")
                        index = int(spec.get("index", 0))
                    else:
                        raise CastError(
                            ErrorCode.INVALID_INPUT,
                            f"Invalid port_mapping entry for {port_name!r}: {spec!r}",
                            step_id=call.step_id,
                        )

                    node_output = output_refs.get(node_id)
                    if not isinstance(node_output, dict):
                        raise CastError(
                            ErrorCode.INVALID_OUTPUT,
                            f"ComfyUI output_refs missing node {node_id!r} for port {port_name!r}.",
                            step_id=call.step_id,
                        )
                    item = _select_output_item(node_output, field=field, index=index)
                    if item is None:
                        raise CastError(
                            ErrorCode.INVALID_OUTPUT,
                            f"No downloadable file reference on ComfyUI node {node_id!r} for port {port_name!r}.",
                            step_id=call.step_id,
                        )

                    filename = str(item["filename"])
                    params = {
                        "filename": filename,
                        "subfolder": str(item.get("subfolder") or ""),
                        "type": str(item.get("type") or "output"),
                    }
                    resp = client.get(f"{endpoint}/view", params=params)
                    resp.raise_for_status()

                    raw_suffix = Path(filename).suffix.lower()
                    suffix = raw_suffix if (raw_suffix and "/" not in raw_suffix and "\\" not in raw_suffix and ".." not in raw_suffix) else ".png"
                    safe_port = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(port_name)) or "output"
                    dest = (resolved_output_dir / f"{safe_port}_{uuid.uuid4().hex[:8]}{suffix}").resolve()
                    if not dest.is_relative_to(resolved_output_dir):
                        raise CastError(
                            ErrorCode.INVALID_OUTPUT,
                            f"Resolved ComfyUI output path escapes step output_dir for port {port_name!r}.",
                            step_id=call.step_id,
                        )
                    dest.write_bytes(resp.content)
                    outputs[str(port_name)] = str(dest)
        except CastError:
            raise
        except httpx.HTTPError as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"ComfyUI GET /view failed: {exc}",
                step_id=call.step_id,
                retryable=True,
            ) from exc

        return {"outputs": outputs}

    def _free(self, endpoint: str, call: ToolCall) -> dict[str, Any]:
        payload = {
            "unload_models": bool(call.args.get("unload_models", True)),
            "free_memory": bool(call.args.get("free_memory", True)),
        }
        timeout_sec = min(float(call.timeout_sec), 30.0)
        try:
            with self._client_factory(timeout_sec) as client:
                resp = client.post(f"{endpoint}/free", json=payload)
        except httpx.HTTPError as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"ComfyUI POST /free failed: {exc}",
                step_id=call.step_id,
                retryable=True,
            ) from exc
        return {"accepted": resp.status_code == 200}

    def _interrupt(self, endpoint: str, call: ToolCall) -> dict[str, Any]:
        prompt_id = str(call.args["prompt_id"])
        timeout_sec = min(float(call.timeout_sec), 15.0)
        deleted_from_queue = False
        interrupted = False
        stopped = False

        try:
            with self._client_factory(timeout_sec) as client:
                was_pending = False
                was_running = False
                q_before = client.get(f"{endpoint}/queue")
                if q_before.status_code == 200:
                    qb = q_before.json()
                    if isinstance(qb, dict):
                        was_pending = _queue_contains_prompt(qb.get("queue_pending") or [], prompt_id)
                        was_running = _queue_contains_prompt(qb.get("queue_running") or [], prompt_id)

                # Step 1: Always delete pending entry first.
                del_resp = client.post(f"{endpoint}/queue", json={"delete": [prompt_id]})
                if del_resp.status_code == 200 and was_pending:
                    deleted_from_queue = True

                # Step 2: Interrupt active execution if running (or state uncertain).
                if was_running or not was_pending:
                    int_resp = client.post(f"{endpoint}/interrupt", json={"prompt_id": prompt_id})
                    if int_resp.status_code != 200:
                        int_resp = client.post(f"{endpoint}/interrupt")
                    interrupted = int_resp.status_code == 200

                # Step 3: Verify stop via GET /queue and GET /history/{prompt_id}.
                # Only confirm `stopped=True` on an authoritative terminal status or verified pending removal.
                verify_deadline = time.monotonic() + min(3.0, timeout_sec)
                while time.monotonic() <= verify_deadline:
                    ext_status, _, _ = self._reconcile_prompt_http(client, endpoint, prompt_id)
                    if ext_status in ("succeeded", "failed", "interrupted"):
                        stopped = True
                        break
                    if ext_status == "not_found" and was_pending and deleted_from_queue and not was_running:
                        stopped = True
                        break
                    time.sleep(0.2)
        except httpx.HTTPError as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"ComfyUI interrupt failed for prompt {prompt_id}: {exc}",
                step_id=call.step_id,
                retryable=True,
            ) from exc

        return {
            "deleted_from_queue": deleted_from_queue,
            "interrupted": interrupted,
            "stopped": stopped,
        }


def create_adapter() -> ComfyUIAdapter:
    return ComfyUIAdapter()
