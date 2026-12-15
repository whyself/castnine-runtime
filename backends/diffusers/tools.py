"""Host-side Diffusers atomic tool adapter.

Communicates exclusively over loopback HTTP with the managed worker_entry.py
subprocess. NEVER imports torch or diffusers in the control-plane process.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import ProgressEvent, ToolCall
from cast_runtime.workers.base import BackendAdapter, ManagedWorker, ProgressCallback

DIFFUSERS_TOOLS: frozenset[str] = frozenset(
    {
        "diffusers_load",
        "diffusers_generate",
        "diffusers_drop_handles",
        "diffusers_cancel",
        "diffusers_release",
    }
)


def _map_worker_error(body: dict[str, Any], step_id: str | None) -> CastError:
    raw_code = str(body.get("code") or ErrorCode.BACKEND_FAILED.value)
    try:
        code = ErrorCode(raw_code)
    except ValueError:
        code = ErrorCode.BACKEND_FAILED
    return CastError(
        code,
        str(body.get("message") or "Diffusers worker error"),
        step_id=step_id,
        retryable=bool(body.get("retryable", True)),
        details=dict(body.get("details") or {}),
    )


class DiffusersAdapter(BackendAdapter):
    backend_id = "diffusers"

    def __init__(
        self,
        client_factory: Callable[[float], httpx.Client] | None = None,
    ) -> None:
        # Loopback HTTP only: avoid Windows SSL CA store enumeration & proxy interception.
        self._client_factory = client_factory or (
            lambda timeout: httpx.Client(timeout=timeout, trust_env=False, verify=False)
        )

    def supported_tools(self) -> set[str]:
        return set(DIFFUSERS_TOOLS)

    def concurrent_tools(self) -> set[str]:
        return {"diffusers_cancel"}

    def execute(
        self,
        call: ToolCall,
        worker: ManagedWorker,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        if not worker.endpoint:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"Diffusers worker {worker.worker_id!r} has no HTTP endpoint.",
                step_id=call.step_id,
            )

        if call.tool == "diffusers_load":
            return self._post_json(
                worker.endpoint,
                "/load",
                call.args,
                timeout_sec=float(call.timeout_sec),
                step_id=call.step_id,
                uncertain_on_error=True,
            )
        if call.tool == "diffusers_generate":
            return self._generate_stream(call, worker.endpoint, on_progress)
        if call.tool == "diffusers_cancel":
            payload = {"call_id": call.args.get("call_id")}
            return self._post_json(
                worker.endpoint,
                "/cancel",
                payload,
                timeout_sec=min(float(call.timeout_sec), 10.0),
                step_id=call.step_id,
            )
        if call.tool == "diffusers_release":
            return self._post_json(
                worker.endpoint,
                "/release",
                {},
                timeout_sec=min(float(call.timeout_sec), 30.0),
                step_id=call.step_id,
            )
        if call.tool == "diffusers_drop_handles":
            return self._post_json(
                worker.endpoint,
                "/drop_handles",
                {"handle_ids": list(call.args.get("handle_ids") or [])},
                timeout_sec=min(float(call.timeout_sec), 30.0),
                step_id=call.step_id,
            )

        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Unsupported Diffusers tool: {call.tool!r}",
            step_id=call.step_id,
        )

    def _post_json(
        self,
        endpoint: str,
        path: str,
        payload: dict[str, Any],
        *,
        timeout_sec: float,
        step_id: str | None,
        uncertain_on_error: bool = False,
    ) -> dict[str, Any]:
        url = f"{endpoint.rstrip('/')}{path}"
        err_details = {"execution_uncertain": True} if uncertain_on_error else {}
        try:
            with self._client_factory(timeout_sec) as client:
                resp = client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"Diffusers worker request {path} timed out after {timeout_sec}s.",
                step_id=step_id,
                retryable=True,
                details=err_details,
            ) from exc
        except httpx.HTTPError as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"Diffusers worker HTTP error on {path}: {exc}",
                step_id=step_id,
                retryable=True,
                details=err_details,
            ) from exc

        try:
            body = resp.json()
        except ValueError as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"Diffusers worker returned non-JSON response on {path} (HTTP {resp.status_code}).",
                step_id=step_id,
            ) from exc

        if resp.status_code >= 400:
            raise _map_worker_error(body if isinstance(body, dict) else {}, step_id)

        result = body.get("result") if isinstance(body, dict) else None
        if not isinstance(result, dict):
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"Diffusers worker response on {path} missing 'result' object.",
                step_id=step_id,
            )
        return result

    def _generate_stream(
        self,
        call: ToolCall,
        endpoint: str,
        on_progress: ProgressCallback | None,
    ) -> dict[str, Any]:
        url = f"{endpoint.rstrip('/')}/generate"
        payload = dict(call.args)
        payload["call_id"] = call.call_id
        timeout_sec = float(call.timeout_sec)

        final_result: dict[str, Any] | None = None
        try:
            with self._client_factory(timeout_sec) as client:
                with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code >= 400:
                        raw = resp.read().decode("utf-8", errors="replace")
                        try:
                            err_body = json.loads(raw)
                        except ValueError:
                            err_body = {"message": raw or f"HTTP {resp.status_code}"}
                        raise _map_worker_error(err_body, call.step_id)

                    for line in resp.iter_lines():
                        if not line:
                            continue
                        event = json.loads(line)
                        ev_type = event.get("type")
                        if ev_type == "progress":
                            if on_progress is not None and call.run_id:
                                on_progress(
                                    ProgressEvent(
                                        run_id=call.run_id,
                                        step_id=call.step_id,
                                        event_type="progress",
                                        current=event.get("current"),
                                        total=event.get("total"),
                                        message=str(event.get("message") or ""),
                                    )
                                )
                        elif ev_type == "result":
                            res = event.get("result")
                            if isinstance(res, dict):
                                final_result = res
                        elif ev_type == "error":
                            raise _map_worker_error(event, call.step_id)
        except CastError:
            raise
        except httpx.TimeoutException as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"diffusers_generate timed out after {timeout_sec}s.",
                step_id=call.step_id,
                retryable=True,
                details={"execution_uncertain": True, "timeout_sec": timeout_sec},
            ) from exc
        except httpx.HTTPError as exc:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"Diffusers worker connection error during generate: {exc}",
                step_id=call.step_id,
                retryable=True,
                details={"execution_uncertain": True},
            ) from exc

        if final_result is None:
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                "Diffusers worker closed generate stream without returning a final result.",
                step_id=call.step_id,
                retryable=True,
                details={"execution_uncertain": True},
            )
        return final_result


def create_adapter() -> DiffusersAdapter:
    return DiffusersAdapter()
