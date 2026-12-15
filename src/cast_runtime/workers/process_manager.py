"""Managed isolated worker subprocess lifecycle tools.

Implements the three backend-agnostic process tools:
- worker_start
- worker_probe
- worker_terminate

Strictly verifies pre-built uv environments without installing packages at
runtime, binds CUDA_VISIBLE_DEVICES to the configured single GPU, tracks
active workers in a lightweight persisted state file for restart recovery,
isolates worker temp files under temp_dir/workers, and terminates entire
process trees safely on Windows (Win32 Job Objects + taskkill /T /F) and POSIX.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import AliveWorkerInfo, new_id, utc_now_iso
from cast_runtime.workers.base import ManagedWorker
from cast_runtime.workers.probe import parse_cuda_index

# ---------------------------------------------------------------------------
# Platform process-tree primitives (Win32 Job Object + PID liveness)
# ---------------------------------------------------------------------------

_STILL_ACTIVE = 259
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_ERROR_ACCESS_DENIED = 5
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


if os.name == "nt":
    from ctypes import wintypes

    class _JobObjectBasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JobObjectExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobObjectBasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


class Win32JobObject:
    """Thin Win32 Job Object wrapper ensuring full process-tree cleanup on close."""

    def __init__(self, handle: int) -> None:
        self._handle: int | None = handle

    @classmethod
    def create_and_assign(cls, proc: subprocess.Popen[bytes]) -> Win32JobObject | None:
        if os.name != "nt":
            return None
        handle = _kernel32.CreateJobObjectW(None, None)
        if not handle:
            return None

        info = _JobObjectExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = _kernel32.SetInformationJobObject(
            handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            _kernel32.CloseHandle(handle)
            return None

        proc_handle = getattr(proc, "_handle", None)
        if not proc_handle or not _kernel32.AssignProcessToJobObject(handle, int(proc_handle)):
            _kernel32.CloseHandle(handle)
            return None

        return cls(int(handle))

    def terminate(self, exit_code: int = 1) -> bool:
        if os.name != "nt" or self._handle is None:
            return False
        ok = bool(_kernel32.TerminateJobObject(self._handle, int(exit_code)))
        self.close()
        return ok

    def close(self) -> None:
        if os.name != "nt" or self._handle is None:
            return
        try:
            _kernel32.CloseHandle(self._handle)
        finally:
            self._handle = None


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
        try:
            exit_code = wintypes.DWORD(0)
            if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == _STILL_ACTIVE
        finally:
            _kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _wait_pid_exit(pid: int, timeout_sec: float) -> bool:
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    while time.monotonic() < deadline:
        if not is_pid_alive(pid):
            return True
        time.sleep(0.1)
    return not is_pid_alive(pid)


def _taskkill_tree(pid: int) -> None:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=10.0,
            check=False,
            creationflags=creationflags,
        )
    except Exception:
        pass


def terminate_pid_tree(pid: int, grace_sec: float = 5.0) -> tuple[bool, int | None]:
    """Terminate an OS process tree by PID (used for persisted orphan recovery)."""
    if not is_pid_alive(pid):
        return True, None

    if os.name == "nt":
        _taskkill_tree(pid)
        return _wait_pid_exit(pid, max(2.0, float(grace_sec))), None

    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    if _wait_pid_exit(pid, grace_sec):
        return True, None

    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    return _wait_pid_exit(pid, 5.0), None


def terminate_process_tree(
    proc: subprocess.Popen[bytes],
    grace_sec: float = 5.0,
    job_handle: Win32JobObject | None = None,
) -> tuple[bool, int | None]:
    """Terminate a managed subprocess and its entire child tree, returning (terminated, exit_code)."""
    pid = proc.pid
    if proc.poll() is not None:
        if job_handle is not None:
            job_handle.close()
        return True, proc.returncode

    if os.name == "nt":
        # Wait briefly if caller already requested graceful shutdown, then force-kill full tree.
        if job_handle is not None:
            job_handle.terminate(1)
        if proc.poll() is None or is_pid_alive(pid):
            _taskkill_tree(pid)
        if proc.poll() is None:
            try:
                proc.wait(timeout=max(2.0, float(grace_sec)))
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        exited = proc.poll() is not None and not is_pid_alive(pid)
        return exited, proc.returncode

    # POSIX: graceful SIGTERM to process group, then SIGKILL on timeout.
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except OSError:
            pass

    try:
        code = proc.wait(timeout=max(0.1, float(grace_sec)))
        return not is_pid_alive(pid), code
    except subprocess.TimeoutExpired:
        pass

    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except OSError:
            pass

    try:
        code = proc.wait(timeout=5.0)
        return not is_pid_alive(pid), code
    except subprocess.TimeoutExpired:
        return False, proc.poll()


# ---------------------------------------------------------------------------
# Environment & command builders
# ---------------------------------------------------------------------------


def allocate_loopback_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def _read_ready_marker(env_dir: Path) -> dict[str, Any]:
    marker = env_dir / ".ready.json"
    if not marker.is_file():
        return {}
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def resolve_venv_python(env_dir: Path) -> Path | None:
    marker = _read_ready_marker(env_dir)
    marked_py = marker.get("python_executable")
    if marked_py:
        p = Path(str(marked_py))
        if p.is_file():
            return p
    candidates = [
        env_dir / ".venv" / "Scripts" / "python.exe",
        env_dir / ".venv" / "bin" / "python",
        env_dir / "Scripts" / "python.exe",
        env_dir / "bin" / "python",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def resolve_comfyui_entrypoint(env_dir: Path, launch_args: dict[str, Any] | None = None) -> Path | None:
    if launch_args and launch_args.get("comfyui_dir"):
        custom = Path(str(launch_args["comfyui_dir"])) / "main.py"
        if custom.is_file():
            return custom
    marker = _read_ready_marker(env_dir)
    marked_engine = marker.get("engine_dir")
    if marked_engine:
        candidate = Path(str(marked_engine)) / "main.py"
        if candidate.is_file():
            return candidate
    for rel in ("engine/main.py", "ComfyUI/main.py", "src/main.py", "main.py"):
        candidate = env_dir / rel
        if candidate.is_file():
            return candidate
    return None


def write_comfyui_extra_model_paths(
    target_yaml: Path,
    weights_dir: Path,
    folders: dict[str, str] | None = None,
) -> Path:
    mapping = dict(
        folders
        or {
            "checkpoints": "checkpoints",
            "diffusion_models": "diffusion_models",
            "text_encoders": "text_encoders",
            "upscale_models": "upscale_models",
            "vae": "vae",
            "clip": "clip",
        }
    )
    payload = {
        "cast_shared_weights": {
            "base_path": weights_dir.resolve().as_posix(),
            **mapping,
        }
    }
    target_yaml.parent.mkdir(parents=True, exist_ok=True)
    target_yaml.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return target_yaml


def build_comfyui_command(
    python_exe: Path,
    main_py: Path,
    port: int,
    extra_model_paths_yaml: Path,
    launch_args: dict[str, Any] | None = None,
) -> list[str]:
    args = dict(launch_args or {})
    cmd = [
        str(python_exe),
        str(main_py),
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--extra-model-paths-config",
        str(extra_model_paths_yaml),
        "--cache-none",
    ]
    # Omit --normalvram on default mode; only forward --lowvram when explicitly selected.
    vram_mode = str(args.get("vram_mode") or "default").lower()
    if vram_mode == "lowvram":
        cmd.append("--lowvram")
    elif vram_mode not in ("default", "normal", ""):
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Unsupported ComfyUI vram_mode: {vram_mode!r}",
            details={"vram_mode": vram_mode},
        )
    return cmd


def build_diffusers_command(
    python_exe: Path,
    worker_entry: Path,
    port: int,
) -> list[str]:
    return [
        str(python_exe),
        str(worker_entry),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]


def build_worker_env(
    device_id: str,
    weights_dir: Path,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["CAST_WEIGHTS_DIR"] = str(weights_dir.resolve())
    cuda_idx = parse_cuda_index(device_id)
    if cuda_idx is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_idx)
    if extra_env:
        env.update(extra_env)
    return env


# ---------------------------------------------------------------------------
# ProcessManager
# ---------------------------------------------------------------------------


class ProcessManager:
    """Manages isolated worker subprocesses across all declared backends."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._workers: dict[str, ManagedWorker] = {}
        self._log_handles: dict[str, Any] = {}
        self._load_persisted_workers()

    @property
    def workers_state_path(self) -> Path:
        return self.config.locks_dir / "workers_state.json"

    @property
    def workers_temp_dir(self) -> Path:
        return self.config.temp_dir / "workers"

    def _load_persisted_workers(self) -> None:
        state_path = self.workers_state_path
        if not state_path.is_file():
            return
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, list):
            return

        changed = False
        now_mono = time.monotonic()
        with self._lock:
            for item in raw:
                if not isinstance(item, dict):
                    changed = True
                    continue
                try:
                    pid = int(item["pid"])
                    worker_id = str(item["worker_id"])
                except (KeyError, ValueError, TypeError):
                    changed = True
                    continue

                if not is_pid_alive(pid):
                    changed = True
                    continue

                temp_files = [Path(p) for p in (item.get("temp_files") or []) if isinstance(p, str)]
                self._workers[worker_id] = ManagedWorker(
                    worker_id=worker_id,
                    backend_id=str(item.get("backend_id") or ""),
                    env_profile_id=str(item.get("env_profile_id") or ""),
                    device_id=str(item.get("device_id") or self.config.device),
                    worker_config_hash=str(item.get("worker_config_hash") or ""),
                    pid=pid,
                    endpoint=str(item.get("endpoint") or ""),
                    process=None,
                    launch_args=dict(item.get("launch_args") or {}),
                    loaded_fingerprint=None,
                    state="idle",
                    started_at=str(item.get("started_at") or ""),
                    started_mono=now_mono,
                    last_active_at=str(item.get("started_at") or ""),
                    temp_files=temp_files,
                    managed_by_pid=True,
                )

            if changed:
                self._persist_workers_locked()

    def _persist_workers_locked(self) -> None:
        records: list[dict[str, Any]] = []
        for worker in self._workers.values():
            # Persist only real OS-managed workers (skip in-process mock workers).
            if worker.process is None and not worker.managed_by_pid:
                continue
            records.append(
                {
                    "worker_id": worker.worker_id,
                    "backend_id": worker.backend_id,
                    "env_profile_id": worker.env_profile_id,
                    "device_id": worker.device_id,
                    "worker_config_hash": worker.worker_config_hash,
                    "pid": worker.pid,
                    "endpoint": worker.endpoint,
                    "started_at": worker.started_at,
                    "launch_args": worker.launch_args,
                    "temp_files": [str(p) for p in worker.temp_files],
                }
            )
        state_path = self.workers_state_path
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = state_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
            os.replace(tmp_path, state_path)
        except OSError:
            pass

    def _load_env_template(self, env_profile_id: str) -> dict[str, Any]:
        env_yaml = self.config.env_templates_dir / env_profile_id / "env.yaml"
        if not env_yaml.is_file():
            return {}
        data = yaml.safe_load(env_yaml.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    def _readiness_url(self, backend_id: str, endpoint: str) -> str:
        if backend_id == "comfyui":
            return f"{endpoint}/system_stats"
        return f"{endpoint}/probe"

    def _wait_until_ready(
        self,
        proc: subprocess.Popen[bytes],
        backend_id: str,
        endpoint: str,
        timeout_sec: float,
        log_path: Path | None = None,
    ) -> None:
        url = self._readiness_url(backend_id, endpoint)
        deadline = time.monotonic() + max(1.0, float(timeout_sec))
        with httpx.Client(timeout=2.0, trust_env=False, verify=False) as client:
            while time.monotonic() < deadline:
                exit_code = proc.poll()
                if exit_code is not None:
                    tail = self._read_log_tail(log_path)
                    raise CastError(
                        ErrorCode.BACKEND_FAILED,
                        f"Worker subprocess for {backend_id!r} exited early with code {exit_code}.",
                        details={"exit_code": exit_code, "log_tail": tail},
                    )
                try:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)

        tail = self._read_log_tail(log_path)
        raise CastError(
            ErrorCode.BACKEND_FAILED,
            f"Timed out waiting for {backend_id!r} worker readiness at {url}.",
            details={"endpoint": endpoint, "timeout_sec": timeout_sec, "log_tail": tail},
        )

    @staticmethod
    def _read_log_tail(log_path: Path | None, max_chars: int = 2000) -> str:
        if log_path is None or not log_path.is_file():
            return ""
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
            return text[-max_chars:]
        except OSError:
            return ""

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
        args = dict(launch_args or {})
        env_dir = self.config.envs_dir / env_profile_id
        python_exe = resolve_venv_python(env_dir)
        if python_exe is None:
            raise CastError(
                ErrorCode.MISSING_RESOURCE,
                f"Isolated uv environment for profile {env_profile_id!r} is not built at {env_dir}.",
                hint=f"Run `cast pull {backend_id}` or enable auto_pull before starting the worker.",
                details={"env_profile_id": env_profile_id, "env_dir": str(env_dir)},
            )

        self.config.ensure_data_dirs()
        workers_dir = self.workers_temp_dir
        workers_dir.mkdir(parents=True, exist_ok=True)

        worker_id = new_id(f"wrk_{backend_id}")
        port = allocate_loopback_port("127.0.0.1")
        endpoint = f"http://127.0.0.1:{port}"
        temp_files: list[Path] = []
        env_template = self._load_env_template(env_profile_id)
        extra_env: dict[str, str] = {}

        if backend_id == "diffusers":
            worker_entry = self.config.backends_dir / "diffusers" / "worker_entry.py"
            if not worker_entry.is_file():
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"Diffusers worker entrypoint missing: {worker_entry}",
                )
            cmd = build_diffusers_command(python_exe, worker_entry, port)
            cwd = self.config.repo_root
            mount = env_template.get("shared_weights_mount") or {}
            env_var_name = mount.get("env_var")
            if isinstance(env_var_name, str) and env_var_name:
                extra_env[env_var_name] = str(self.config.weights_dir.resolve())
        elif backend_id == "comfyui":
            main_py = resolve_comfyui_entrypoint(env_dir, args)
            if main_py is None:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"ComfyUI entrypoint main.py not found in isolated env {env_dir}.",
                    hint="Run `cast pull comfyui` or enable auto_pull to install ComfyUI into the isolated env.",
                    details={"env_profile_id": env_profile_id, "env_dir": str(env_dir)},
                )
            mount = env_template.get("shared_weights_mount") or {}
            folders = mount.get("folders") if isinstance(mount, dict) else None
            extra_paths_yaml = workers_dir / f"{worker_id}_extra_model_paths.yaml"
            write_comfyui_extra_model_paths(extra_paths_yaml, self.config.weights_dir, folders)
            temp_files.append(extra_paths_yaml)
            cmd = build_comfyui_command(python_exe, main_py, port, extra_paths_yaml, args)
            cwd = main_py.parent
        else:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Unsupported backend for worker_start: {backend_id!r}",
                details={"backend_id": backend_id},
            )

        env = build_worker_env(device_id, self.config.weights_dir, extra_env)
        log_path = workers_dir / f"{worker_id}.log"
        log_handle = log_path.open("wb")
        temp_files.append(log_path)

        popen_kwargs: dict[str, Any] = {
            "cwd": str(cwd),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": log_handle,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except Exception as exc:
            log_handle.close()
            self._cleanup_temp_files(temp_files)
            raise CastError(
                ErrorCode.BACKEND_FAILED,
                f"Failed to spawn {backend_id!r} worker subprocess: {exc}",
                details={"cmd": cmd},
            ) from exc

        job_handle = Win32JobObject.create_and_assign(proc)

        try:
            self._wait_until_ready(proc, backend_id, endpoint, timeout_sec, log_path=log_path)
        except Exception:
            terminate_process_tree(proc, grace_sec=2.0, job_handle=job_handle)
            log_handle.close()
            self._cleanup_temp_files(temp_files)
            raise

        now_iso = utc_now_iso()
        worker = ManagedWorker(
            worker_id=worker_id,
            backend_id=backend_id,
            env_profile_id=env_profile_id,
            device_id=device_id,
            worker_config_hash=worker_config_hash,
            pid=proc.pid,
            endpoint=endpoint,
            process=proc,
            launch_args=args,
            loaded_fingerprint=None,
            state="idle",
            started_at=now_iso,
            started_mono=time.monotonic(),
            last_active_at=now_iso,
            temp_files=temp_files,
            managed_by_pid=True,
            job_handle=job_handle,
        )
        with self._lock:
            self._workers[worker_id] = worker
            self._log_handles[worker_id] = log_handle
            self._persist_workers_locked()

        return {
            "worker_id": worker_id,
            "pid": proc.pid,
            "endpoint": endpoint,
        }

    def worker_probe(self, worker_id: str, timeout_sec: float = 3.0) -> dict[str, Any]:
        worker = self.get_worker(worker_id)
        alive = worker.is_process_alive()
        healthy = False

        if alive and worker.endpoint:
            url = self._readiness_url(worker.backend_id, worker.endpoint)
            try:
                with httpx.Client(timeout=timeout_sec, trust_env=False, verify=False) as client:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        healthy = True
                        if worker.backend_id == "diffusers":
                            body = resp.json()
                            if isinstance(body, dict) and "loaded_fingerprint" in body:
                                worker.loaded_fingerprint = body["loaded_fingerprint"]
            except Exception:
                healthy = False

        uptime_sec = round(max(0.0, time.monotonic() - worker.started_mono), 3)
        return {
            "alive": alive,
            "healthy": healthy,
            "worker_config_hash": worker.worker_config_hash,
            "loaded_fingerprint": worker.loaded_fingerprint,
            "uptime_sec": uptime_sec,
        }

    def worker_terminate(self, worker_id: str, grace_sec: float = 5.0) -> dict[str, Any]:
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None:
                raise CastError(
                    ErrorCode.NOT_FOUND,
                    f"Managed worker not found: {worker_id!r}",
                    details={"worker_id": worker_id},
                )
            worker.state = "stopping"

        terminated = True
        exit_code: int | None = None

        if worker.process is not None:
            if worker.backend_id == "diffusers" and worker.endpoint and worker.is_process_alive():
                try:
                    with httpx.Client(timeout=1.5, trust_env=False, verify=False) as client:
                        client.post(f"{worker.endpoint}/shutdown", json={})
                except Exception:
                    pass
                try:
                    worker.process.wait(timeout=min(1.5, max(0.2, float(grace_sec))))
                except subprocess.TimeoutExpired:
                    pass
            terminated, exit_code = terminate_process_tree(
                worker.process,
                grace_sec=grace_sec,
                job_handle=worker.job_handle,
            )
            worker.job_handle = None
        elif worker.managed_by_pid:
            if worker.backend_id == "diffusers" and worker.endpoint and is_pid_alive(worker.pid):
                try:
                    with httpx.Client(timeout=1.5, trust_env=False, verify=False) as client:
                        client.post(f"{worker.endpoint}/shutdown", json={})
                except Exception:
                    pass
                _wait_pid_exit(worker.pid, min(1.5, max(0.2, float(grace_sec))))
            terminated, exit_code = terminate_pid_tree(worker.pid, grace_sec=grace_sec)

        with self._lock:
            if terminated:
                worker.state = "stopped"
                worker.loaded_fingerprint = None
                self._workers.pop(worker_id, None)
                handle = self._log_handles.pop(worker_id, None)
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass
                self._cleanup_temp_files(worker.temp_files)
                self._persist_workers_locked()

        return {
            "terminated": terminated,
            "exit_code": exit_code,
        }

    def register_external_worker(self, worker: ManagedWorker) -> None:
        """Register an in-process or mock ManagedWorker handle (useful for testing)."""
        with self._lock:
            self._workers[worker.worker_id] = worker

    def get_worker(self, worker_id: str) -> ManagedWorker:
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None:
                raise CastError(
                    ErrorCode.NOT_FOUND,
                    f"Managed worker not found: {worker_id!r}",
                    details={"worker_id": worker_id},
                )
            return worker

    def list_alive_workers(self) -> list[AliveWorkerInfo]:
        alive_list: list[AliveWorkerInfo] = []
        dead_ids: list[str] = []
        with self._lock:
            for wid, worker in list(self._workers.items()):
                if worker.is_process_alive():
                    alive_list.append(worker.to_alive_info())
                else:
                    dead_ids.append(wid)
            for wid in dead_ids:
                dead = self._workers.pop(wid, None)
                handle = self._log_handles.pop(wid, None)
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass
                if dead is not None:
                    if dead.job_handle is not None:
                        dead.job_handle.close()
                        dead.job_handle = None
                    self._cleanup_temp_files(dead.temp_files)
            if dead_ids:
                self._persist_workers_locked()
        return alive_list

    def set_loaded_fingerprint(self, worker_id: str, fingerprint: str | None) -> None:
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is not None:
                worker.loaded_fingerprint = fingerprint
                worker.last_active_at = utc_now_iso()

    def set_worker_state(self, worker_id: str, state: str) -> None:
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is not None:
                worker.state = state
                worker.last_active_at = utc_now_iso()

    def terminate_all(self, grace_sec: float = 3.0) -> None:
        with self._lock:
            ids = list(self._workers.keys())
        for wid in ids:
            try:
                self.worker_terminate(wid, grace_sec=grace_sec)
            except Exception:
                pass

    @staticmethod
    def _cleanup_temp_files(paths: list[Path]) -> None:
        for path in paths:
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
