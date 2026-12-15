"""Base abstractions for managed backend tool adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
import subprocess
from typing import Any

import yaml

from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import AliveWorkerInfo, ProgressEvent, ToolCall

ProgressCallback = Callable[[ProgressEvent], None]


@dataclass
class ManagedWorker:
    """In-memory handle for one managed isolated worker subprocess."""

    worker_id: str
    backend_id: str
    env_profile_id: str
    device_id: str
    worker_config_hash: str
    pid: int
    endpoint: str
    process: subprocess.Popen[bytes] | None
    launch_args: dict[str, Any] = field(default_factory=dict)
    loaded_fingerprint: str | None = None
    state: str = "idle"
    started_at: str = ""
    started_mono: float = 0.0
    last_active_at: str = ""
    temp_files: list[Path] = field(default_factory=list)
    managed_by_pid: bool = False
    job_handle: Any = None

    def is_process_alive(self) -> bool:
        if self.process is not None:
            return self.process.poll() is None
        if self.managed_by_pid:
            from cast_runtime.workers.process_manager import is_pid_alive

            return is_pid_alive(self.pid)
        return self.state != "stopped"

    def to_alive_info(self) -> AliveWorkerInfo:
        return AliveWorkerInfo(
            worker_id=self.worker_id,
            backend_id=self.backend_id,
            env_profile_id=self.env_profile_id,
            worker_config_hash=self.worker_config_hash,
            pid=self.pid,
            endpoint=self.endpoint,
            loaded_fingerprint=self.loaded_fingerprint,
            state=self.state,
            started_at=self.started_at,
            last_active_at=self.last_active_at,
        )


class BackendAdapter(ABC):
    """Host-side zero-invasion bridge executing declared native backend tools."""

    backend_id: str

    @abstractmethod
    def supported_tools(self) -> set[str]:
        """Return the set of native tool names implemented by this adapter."""

    def concurrent_tools(self) -> set[str]:
        """Tools allowed to run concurrently while another tool is in-flight."""
        return set()

    @abstractmethod
    def execute(
        self,
        call: ToolCall,
        worker: ManagedWorker,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Execute a single atomic tool call and return its structured result dict."""


def load_backend_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise CastError(
            ErrorCode.NOT_FOUND,
            f"Backend manifest not found: {manifest_path}",
        )
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Backend manifest must be a YAML mapping: {manifest_path}",
        )
    required_keys = (
        "schema_version",
        "backend_id",
        "adapter",
        "engine_version",
        "default_env_profile",
        "hardware_requirements",
        "tools",
        "capabilities",
    )
    missing = [k for k in required_keys if k not in raw]
    if missing:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Backend manifest {manifest_path} missing required keys: {', '.join(missing)}",
            details={"missing_keys": missing},
        )
    return raw
