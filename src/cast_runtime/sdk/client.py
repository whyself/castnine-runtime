"""Stateless HTTP client SDK for the Cast Runtime local service."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import yaml

from cast_runtime.errors import CastError, ErrorCode, ErrorPayload
from cast_runtime.models import (
    ArtifactKind,
    ArtifactRecord,
    BudgetConstraints,
    ExecutionPlan,
    HardwareSnapshot,
    ProgressEvent,
    QualityConstraints,
    QueueSnapshot,
    RunRecord,
    RunStatus,
    StepKind,
    StepSpec,
    Workflow,
)

WAIT_STOP_STATUSES: frozenset[RunStatus] = frozenset(
    {
        RunStatus.SUCCEEDED,
        RunStatus.FAILED,
        RunStatus.CANCELLED,
        RunStatus.UNKNOWN,
    }
)

_EXT_TO_KIND: dict[str, ArtifactKind] = {
    ".png": ArtifactKind.IMAGE,
    ".jpg": ArtifactKind.IMAGE,
    ".jpeg": ArtifactKind.IMAGE,
    ".webp": ArtifactKind.IMAGE,
    ".mp4": ArtifactKind.VIDEO,
    ".mkv": ArtifactKind.VIDEO,
    ".mov": ArtifactKind.VIDEO,
    ".webm": ArtifactKind.VIDEO,
    ".wav": ArtifactKind.AUDIO,
    ".flac": ArtifactKind.AUDIO,
    ".mp3": ArtifactKind.AUDIO,
    ".safetensors": ArtifactKind.TENSOR,
    ".npy": ArtifactKind.TENSOR,
    ".json": ArtifactKind.JSON,
    ".txt": ArtifactKind.TEXT,
    ".srt": ArtifactKind.TEXT,
    ".vtt": ArtifactKind.TEXT,
}

_TEXT_PORTS: frozenset[str] = frozenset({"prompt", "negative_prompt", "text", "caption"})


class QueueResponse(QueueSnapshot):
    """Queue snapshot extended with live hardware probe telemetry."""

    hardware: HardwareSnapshot | None = None


def infer_artifact_kind(path: Path) -> ArtifactKind:
    ext = path.suffix.lower()
    if ext not in _EXT_TO_KIND:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Cannot infer artifact kind from extension {ext!r} for {path}",
            hint="Upload the file explicitly with client.upload_artifact(path, kind=...).",
        )
    return _EXT_TO_KIND[ext]


def _normalize_step_dict(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    step = dict(item)
    if "step_id" not in step and "id" in step:
        step["step_id"] = step.pop("id")
    if isinstance(step.get("steps"), list):
        step["steps"] = [_normalize_step_dict(sub) for sub in step["steps"]]
    return step


def _normalize_workflow_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Accept canonical workflow dict and normalize nested step `id` alias without silently dropping items."""
    data = dict(raw)
    if isinstance(data.get("steps"), list):
        data["steps"] = [_normalize_step_dict(item) for item in data["steps"]]
    return data


def _extract_error(response: httpx.Response) -> CastError:
    status = response.status_code
    try:
        body = response.json()
    except Exception:
        return CastError(
            ErrorCode.BACKEND_FAILED if status >= 500 else ErrorCode.INVALID_INPUT,
            f"HTTP {status}: {response.text[:300]}",
            http_status=status,
        )

    if isinstance(body, dict):
        payload_dict = body.get("error") if isinstance(body.get("error"), dict) else body
        if "code" in payload_dict and "message" in payload_dict:
            try:
                payload = ErrorPayload.model_validate(payload_dict)
                return CastError(
                    payload.code,
                    payload.message,
                    step_id=payload.step_id,
                    hint=payload.hint,
                    retryable=payload.retryable,
                    details=payload.details,
                    http_status=status,
                )
            except Exception:
                pass
        detail = body.get("detail")
        if detail is not None:
            return CastError(
                ErrorCode.INVALID_INPUT if status < 500 else ErrorCode.BACKEND_FAILED,
                str(detail),
                http_status=status,
            )

    return CastError(
        ErrorCode.BACKEND_FAILED if status >= 500 else ErrorCode.INVALID_INPUT,
        f"HTTP {status}: {body}",
        http_status=status,
    )


class CastClient:
    """Stateless client talking exclusively to the local Cast Runtime HTTP service."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8421/v1",
        *,
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        if http_client is not None:
            self._client = http_client
        else:
            is_local_http = self.base_url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=timeout,
                trust_env=not is_local_http,
                verify=not is_local_http,
            )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> CastClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = path if self._owns_client else f"{self.base_url}{path}"
        resp = self._client.request(method, url, **kwargs)
        if resp.status_code >= 400:
            raise _extract_error(resp)
        return resp

    # ------------------------------------------------------------------
    # Discovery & Health
    # ------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health").json()

    def list_models(self, *, ready_only: bool = False) -> list[dict[str, Any]]:
        params = {"ready_only": "true"} if ready_only else None
        data = self._request("GET", "/models", params=params).json()
        return data["models"] if isinstance(data, dict) and "models" in data else data

    def get_model(self, model_id: str) -> dict[str, Any]:
        return self._request("GET", f"/models/{model_id}").json()

    def list_tasks(self, *, ready_only: bool = False) -> list[dict[str, Any]]:
        params = {"ready_only": "true"} if ready_only else None
        data = self._request("GET", "/tasks", params=params).json()
        return data["tasks"] if isinstance(data, dict) and "tasks" in data else data

    def get_task(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"/tasks/{task_id}").json()

    def list_backends(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/backends").json()
        return data["backends"] if isinstance(data, dict) and "backends" in data else data

    # ------------------------------------------------------------------
    # Artifacts
    # ------------------------------------------------------------------

    def upload_artifact(
        self,
        path: str | Path,
        kind: ArtifactKind | str,
        artifact_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRecord:
        file_path = Path(path)
        if not file_path.is_file():
            raise CastError(
                ErrorCode.NOT_FOUND,
                f"Local file not found for upload: {file_path}",
            )
        kind_str = kind.value if isinstance(kind, ArtifactKind) else str(kind)
        form_data: dict[str, str] = {"kind": kind_str}
        if artifact_type is not None:
            form_data["artifact_type"] = artifact_type
        if metadata is not None:
            form_data["metadata"] = json.dumps(metadata, ensure_ascii=False)

        with file_path.open("rb") as fh:
            files = {"file": (file_path.name, fh, "application/octet-stream")}
            resp = self._request("POST", "/artifacts", data=form_data, files=files)
        return ArtifactRecord.model_validate(resp.json())

    def get_artifact(self, artifact_id: str) -> ArtifactRecord:
        return ArtifactRecord.model_validate(self._request("GET", f"/artifacts/{artifact_id}").json())

    def download_artifact(self, artifact_id: str, dest_path: str | Path) -> Path:
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = self._request("GET", f"/artifacts/{artifact_id}/content")
        dest.write_bytes(resp.content)
        return dest

    def _prepare_inputs(self, inputs: dict[str, Any] | None) -> dict[str, str | dict[str, str]]:
        if not inputs:
            return {}
        resolved: dict[str, str | dict[str, str]] = {}
        for port, value in inputs.items():
            if isinstance(value, ArtifactRecord):
                resolved[port] = value.artifact_id
            elif isinstance(value, dict):
                if "artifact" in value and len(value) == 1:
                    resolved[port] = str(value["artifact"])
                elif "path" in value and "from" not in value and "artifact" not in value:
                    local_path = Path(str(value["path"]))
                    kind = value.get("kind") or infer_artifact_kind(local_path)
                    rec = self.upload_artifact(
                        local_path,
                        kind=kind,
                        artifact_type=value.get("artifact_type"),
                        metadata=value.get("metadata"),
                    )
                    resolved[port] = rec.artifact_id
                else:
                    resolved[port] = value
            elif isinstance(value, Path):
                kind = infer_artifact_kind(value)
                rec = self.upload_artifact(value, kind=kind)
                resolved[port] = rec.artifact_id
            elif isinstance(value, str):
                if port not in _TEXT_PORTS and not value.startswith("art_"):
                    candidate = Path(value)
                    if candidate.suffix.lower() in _EXT_TO_KIND and candidate.is_file():
                        rec = self.upload_artifact(candidate, kind=infer_artifact_kind(candidate))
                        resolved[port] = rec.artifact_id
                        continue
                resolved[port] = value
            else:
                resolved[port] = str(value)
        return resolved

    def _coerce_workflow(
        self,
        workflow: Workflow | dict[str, Any] | str | Path,
        *,
        reuse_cache: bool | None = None,
        auto_pull: bool | None = None,
        upload_local_files: bool = True,
    ) -> tuple[Workflow, bool]:
        """Return (Workflow, has_explicit_workflow_id)."""
        base_dir: Path | None = None
        if isinstance(workflow, (str, Path)):
            path = Path(workflow)
            if not path.is_file():
                raise CastError(ErrorCode.NOT_FOUND, f"Workflow file not found: {path}")
            base_dir = path.parent
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise CastError(ErrorCode.INVALID_INPUT, f"Workflow YAML must be a mapping: {path}")
            explicit_wf_id = bool(loaded.get("workflow_id"))
            wf = Workflow.model_validate(_normalize_workflow_dict(loaded))
        elif isinstance(workflow, Workflow):
            explicit_wf_id = "workflow_id" in workflow.model_fields_set and workflow.workflow_id is not None
            wf = workflow.model_copy(deep=True)
        elif isinstance(workflow, dict):
            explicit_wf_id = bool(workflow.get("workflow_id"))
            wf = Workflow.model_validate(_normalize_workflow_dict(workflow))
        else:
            raise CastError(ErrorCode.INVALID_INPUT, f"Unsupported workflow type: {type(workflow).__name__}")

        def _apply_step_overrides(steps: list[StepSpec]) -> None:
            for step in steps:
                if reuse_cache is not None:
                    step.reuse_cache = reuse_cache
                if upload_local_files and step.inputs:
                    step.inputs = self._prepare_inputs(step.inputs)
                if (
                    step.task == "comfyui-workflow@1"
                    and isinstance(step.params.get("workflow_api_json"), str)
                ):
                    raw_graph = str(step.params["workflow_api_json"])
                    cand = (base_dir / raw_graph) if base_dir is not None else Path(raw_graph)
                    if not cand.is_file():
                        cand = Path(raw_graph)
                    if cand.is_file():
                        step.params["workflow_api_json"] = json.loads(cand.read_text(encoding="utf-8"))
                if step.steps:
                    _apply_step_overrides(step.steps)

        if auto_pull is not None:
            wf.auto_pull = auto_pull
        _apply_step_overrides(wf.steps)
        return wf, explicit_wf_id

    @staticmethod
    def _dump_workflow_payload(wf: Workflow, *, explicit_workflow_id: bool) -> dict[str, Any]:
        exclude = None if explicit_workflow_id else {"workflow_id"}
        return wf.model_dump(mode="json", exclude=exclude)

    # ------------------------------------------------------------------
    # Planning & Execution Entries (all unified into Workflow)
    # ------------------------------------------------------------------

    def plan(
        self,
        workflow: Workflow | dict[str, Any] | str | Path,
        *,
        device: str | None = None,
    ) -> ExecutionPlan:
        wf, explicit_wf_id = self._coerce_workflow(workflow, upload_local_files=True)
        body: dict[str, Any] = {
            "workflow": self._dump_workflow_payload(wf, explicit_workflow_id=explicit_wf_id)
        }
        if device is not None:
            body["device"] = device
        resp = self._request("POST", "/plans", json=body)
        return ExecutionPlan.model_validate(resp.json())

    def run_workflow(
        self,
        workflow: Workflow | dict[str, Any] | str | Path,
        *,
        reuse_cache: bool | None = None,
        auto_pull: bool | None = None,
        idempotency_key: str | None = None,
    ) -> RunRecord:
        wf, explicit_wf_id = self._coerce_workflow(
            workflow, reuse_cache=reuse_cache, auto_pull=auto_pull
        )
        headers: dict[str, str] = {}
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        payload = self._dump_workflow_payload(wf, explicit_workflow_id=explicit_wf_id)
        resp = self._request("POST", "/runs", json=payload, headers=headers)
        return RunRecord.model_validate(resp.json())

    def run_model(
        self,
        model: str,
        operation: str,
        inputs: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        quality: QualityConstraints | dict[str, Any] | None = None,
        budget: BudgetConstraints | dict[str, Any] | None = None,
        reuse_cache: bool = True,
        auto_pull: bool = False,
        *,
        unit_id: str | None = None,
        weight_variant: str | None = None,
        implementation_id: str | None = None,
        backend: str | None = None,
        profile: str | None = None,
        idempotency_key: str | None = None,
    ) -> RunRecord:
        step = StepSpec(
            step_id="main",
            kind=StepKind.MODEL,
            model=model,
            operation=operation,
            unit_id=unit_id,
            weight_variant=weight_variant,
            implementation_id=implementation_id,
            backend=backend,
            profile=profile,
            inputs=self._prepare_inputs(inputs),
            params=dict(params or {}),
            options=dict(options or {}),
            reuse_cache=reuse_cache,
        )
        wf = Workflow(
            steps=[step],
            auto_pull=auto_pull,
            quality=QualityConstraints.model_validate(quality) if isinstance(quality, dict) else (quality or QualityConstraints()),
            budget=BudgetConstraints.model_validate(budget) if isinstance(budget, dict) else (budget or BudgetConstraints()),
        )
        return self.run_workflow(wf, idempotency_key=idempotency_key)

    def run_task(
        self,
        task: str,
        inputs: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        model: str = "auto",
        backend: str = "auto",
        options: dict[str, Any] | None = None,
        quality: QualityConstraints | dict[str, Any] | None = None,
        budget: BudgetConstraints | dict[str, Any] | None = None,
        reuse_cache: bool = True,
        auto_pull: bool = False,
        *,
        recipe: str | None = None,
        unit_id: str | None = None,
        weight_variant: str | None = None,
        profile: str | None = None,
        idempotency_key: str | None = None,
    ) -> RunRecord:
        step = StepSpec(
            step_id="main",
            kind=StepKind.TASK,
            task=task,
            recipe=recipe,
            model=model,
            backend=backend,
            unit_id=unit_id,
            weight_variant=weight_variant,
            profile=profile,
            inputs=self._prepare_inputs(inputs),
            params=dict(params or {}),
            options=dict(options or {}),
            reuse_cache=reuse_cache,
        )
        wf = Workflow(
            steps=[step],
            auto_pull=auto_pull,
            quality=QualityConstraints.model_validate(quality) if isinstance(quality, dict) else (quality or QualityConstraints()),
            budget=BudgetConstraints.model_validate(budget) if isinstance(budget, dict) else (budget or BudgetConstraints()),
        )
        return self.run_workflow(wf, idempotency_key=idempotency_key)

    def run_comfyui_workflow(
        self,
        workflow_api_json: dict[str, Any] | str | Path,
        *,
        inputs: dict[str, Any] | None = None,
        node_overrides: dict[str, dict[str, Any]] | None = None,
        input_node_mapping: dict[str, dict[str, str]] | None = None,
        output_node_mapping: dict[str, dict[str, str]] | None = None,
        options: dict[str, Any] | None = None,
        quality: QualityConstraints | dict[str, Any] | None = None,
        budget: BudgetConstraints | dict[str, Any] | None = None,
        reuse_cache: bool = True,
        auto_pull: bool = False,
        profile: str | None = None,
        idempotency_key: str | None = None,
    ) -> RunRecord:
        if isinstance(workflow_api_json, (str, Path)):
            graph_path = Path(workflow_api_json)
            if not graph_path.is_file():
                raise CastError(ErrorCode.NOT_FOUND, f"ComfyUI workflow JSON file not found: {graph_path}")
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
            if not isinstance(graph, dict):
                raise CastError(ErrorCode.INVALID_INPUT, f"ComfyUI workflow JSON must be an object: {graph_path}")
        else:
            graph = dict(workflow_api_json)

        params: dict[str, Any] = {"workflow_api_json": graph}
        if node_overrides:
            params["node_overrides"] = dict(node_overrides)
        if input_node_mapping:
            params["input_node_mapping"] = dict(input_node_mapping)
        if output_node_mapping:
            params["output_node_mapping"] = dict(output_node_mapping)

        return self.run_task(
            task="comfyui-workflow@1",
            inputs=inputs,
            params=params,
            model="auto",
            backend="comfyui",
            options=options,
            quality=quality,
            budget=budget,
            reuse_cache=reuse_cache,
            auto_pull=auto_pull,
            profile=profile,
            idempotency_key=idempotency_key,
        )

    # ------------------------------------------------------------------
    # Run Lifecycle Control, Events, Queue & GC
    # ------------------------------------------------------------------

    def get_run(self, run_id: str) -> RunRecord:
        return RunRecord.model_validate(self._request("GET", f"/runs/{run_id}").json())

    def stream_events(self, run_id: str) -> Iterator[ProgressEvent]:
        url = f"/runs/{run_id}/events" if self._owns_client else f"{self.base_url}/runs/{run_id}/events"
        stream_kwargs: dict[str, Any] = {"headers": {"Accept": "text/event-stream"}}
        if self._owns_client:
            # Disable read timeout on long-lived SSE streams (server sends keepalive every 0.5s).
            stream_kwargs["timeout"] = httpx.Timeout(connect=10.0, read=None, write=10.0, pool=10.0)
        with self._client.stream("GET", url, **stream_kwargs) as resp:
            if resp.status_code >= 400:
                resp.read()
                raise _extract_error(resp)
            data_lines: list[str] = []
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line:
                    if data_lines:
                        raw_data = "\n".join(data_lines)
                        data_lines.clear()
                        try:
                            event = ProgressEvent.model_validate_json(raw_data)
                            yield event
                            if event.event_type == "done":
                                return
                        except Exception:
                            continue
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[5:].strip())

    def wait(
        self,
        run_id: str,
        *,
        poll_interval: float = 0.25,
        timeout: float | None = None,
        on_event: Callable[[ProgressEvent], None] | None = None,
    ) -> RunRecord:
        deadline = time.monotonic() + timeout if timeout is not None else None
        run = self.get_run(run_id)
        if run.status in WAIT_STOP_STATUSES:
            return run

        if on_event is not None:
            sse_failures = 0
            while sse_failures < 5:
                try:
                    for event in self.stream_events(run_id):
                        sse_failures = 0
                        on_event(event)
                        if deadline is not None and time.monotonic() > deadline:
                            raise TimeoutError(f"Timed out waiting for run {run_id}")
                    run = self.get_run(run_id)
                    if run.status in WAIT_STOP_STATUSES:
                        return run
                    # Stream closed before terminal state: brief pause then re-subscribe
                    sse_failures += 1
                    time.sleep(poll_interval)
                except CastError:
                    raise
                except TimeoutError:
                    raise
                except Exception:
                    sse_failures += 1
                    run = self.get_run(run_id)
                    if run.status in WAIT_STOP_STATUSES:
                        return run
                    if deadline is not None and time.monotonic() > deadline:
                        raise TimeoutError(f"Timed out waiting for run {run_id}")
                    time.sleep(min(2.0, poll_interval * sse_failures))

        while True:
            run = self.get_run(run_id)
            if run.status in WAIT_STOP_STATUSES:
                return run
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for run {run_id}")
            time.sleep(poll_interval)

    def cancel(self, run_id: str) -> RunRecord:
        return RunRecord.model_validate(self._request("POST", f"/runs/{run_id}/cancel").json())

    def retry(
        self,
        run_id: str,
        step_id: str,
        overrides: dict[str, Any] | None = None,
    ) -> RunRecord:
        body: dict[str, Any] = {"step_id": step_id}
        if overrides:
            body["overrides"] = overrides
        return RunRecord.model_validate(self._request("POST", f"/runs/{run_id}/retry", json=body).json())

    def reconcile(self, run_id: str, action: str = "probe") -> dict[str, Any]:
        normalized = action.replace("-", "_")
        return self._request("POST", f"/runs/{run_id}/reconcile", json={"action": normalized}).json()

    def get_queue(self) -> QueueResponse:
        return QueueResponse.model_validate(self._request("GET", "/queue").json())

    def gc(
        self,
        *,
        max_age_days: float | None = None,
        max_size_bytes: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"dry_run": dry_run}
        if max_age_days is not None:
            body["max_age_days"] = max_age_days
        if max_size_bytes is not None:
            body["max_size_bytes"] = max_size_bytes
        return self._request("POST", "/gc", json=body).json()
