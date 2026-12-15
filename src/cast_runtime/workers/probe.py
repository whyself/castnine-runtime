"""Independent read-only hardware probe (VRAM + host RAM + alive workers).

Never fabricates hardware metrics: any unavailable field is reported as None.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

from cast_runtime.models import AliveWorkerInfo, HardwareSnapshot, utc_now_iso


def parse_cuda_index(device_id: str | None) -> int | None:
    if not device_id:
        return 0
    text = device_id.strip().lower()
    if text == "cuda":
        return 0
    if text.startswith("cuda:"):
        raw_idx = text.split(":", 1)[1].strip()
        if raw_idx.isdigit():
            return int(raw_idx)
    return None


def _probe_gpu_pynvml(gpu_index: int) -> dict[str, Any] | None:
    try:
        import pynvml  # type: ignore[import-not-found]
    except Exception:
        return None

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        compute_cap: str | None = None
        try:
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            compute_cap = f"{int(major)}.{int(minor)}"
        except Exception:
            compute_cap = None
        return {
            "device_name": name,
            "compute_capability": compute_cap,
            "vram_total_mib": int(mem.total // (1024 * 1024)),
            "vram_used_mib": int(mem.used // (1024 * 1024)),
            "vram_free_mib": int(mem.free // (1024 * 1024)),
        }
    except Exception:
        return None
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _probe_gpu_nvidia_smi(gpu_index: int) -> dict[str, Any] | None:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=name,memory.total,memory.used,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
            creationflags=creationflags,
        )
    except Exception:
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 4:
        return None

    def _to_int(raw: str) -> int | None:
        try:
            return int(round(float(raw)))
        except ValueError:
            return None

    compute_cap = parts[4] if len(parts) >= 5 and parts[4] and parts[4].upper() != "[N/A]" else None
    return {
        "device_name": parts[0] or "unknown",
        "compute_capability": compute_cap,
        "vram_total_mib": _to_int(parts[1]),
        "vram_used_mib": _to_int(parts[2]),
        "vram_free_mib": _to_int(parts[3]),
    }


def probe_gpu(device_id: str = "cuda:0") -> dict[str, Any]:
    gpu_index = parse_cuda_index(device_id)
    if gpu_index is None:
        return {
            "device_name": "unknown",
            "compute_capability": None,
            "vram_total_mib": None,
            "vram_used_mib": None,
            "vram_free_mib": None,
        }

    result = _probe_gpu_pynvml(gpu_index)
    if result is not None:
        return result

    result = _probe_gpu_nvidia_smi(gpu_index)
    if result is not None:
        return result

    return {
        "device_name": "unknown",
        "compute_capability": None,
        "vram_total_mib": None,
        "vram_used_mib": None,
        "vram_free_mib": None,
    }


def _probe_host_ram_windows() -> tuple[int | None, int | None]:
    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    try:
        kernel32 = getattr(ctypes, "windll", None)
        if kernel32 is None:
            return None, None
        ok = kernel32.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        if not ok:
            return None, None
        return (
            int(status.ullTotalPhys // (1024 * 1024)),
            int(status.ullAvailPhys // (1024 * 1024)),
        )
    except Exception:
        return None, None


def _probe_host_ram_procfs() -> tuple[int | None, int | None]:
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                tokens = rest.strip().split()
                if tokens and tokens[0].isdigit():
                    info[key.strip()] = int(tokens[0])
        total_kb = info.get("MemTotal")
        avail_kb = info.get("MemAvailable", info.get("MemFree"))
        return (
            int(total_kb // 1024) if total_kb is not None else None,
            int(avail_kb // 1024) if avail_kb is not None else None,
        )
    except Exception:
        return None, None


def probe_host_ram() -> tuple[int | None, int | None]:
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        return (
            int(vm.total // (1024 * 1024)),
            int(vm.available // (1024 * 1024)),
        )
    except Exception:
        pass

    if sys.platform == "win32":
        return _probe_host_ram_windows()
    return _probe_host_ram_procfs()


def sample_hardware(
    device_id: str = "cuda:0",
    alive_workers: list[AliveWorkerInfo] | None = None,
) -> HardwareSnapshot:
    gpu = probe_gpu(device_id)
    ram_total, ram_avail = probe_host_ram()
    return HardwareSnapshot(
        sampled_at=utc_now_iso(),
        device_id=device_id,
        device_name=gpu["device_name"],
        compute_capability=gpu.get("compute_capability"),
        vram_total_mib=gpu["vram_total_mib"],
        vram_used_mib=gpu["vram_used_mib"],
        vram_free_mib=gpu["vram_free_mib"],
        host_ram_total_mib=ram_total,
        host_ram_available_mib=ram_avail,
        alive_workers=list(alive_workers or []),
    )


class HardwareProbe:
    """Read-only hardware probe wired to the process manager's alive worker list."""

    def __init__(
        self,
        device_id: str = "cuda:0",
        worker_provider: Callable[[], list[AliveWorkerInfo]] | None = None,
    ) -> None:
        self.device_id = device_id
        self._worker_provider = worker_provider

    def sample(self, device_id: str | None = None) -> HardwareSnapshot:
        target_device = device_id or self.device_id
        workers = self._worker_provider() if self._worker_provider is not None else []
        return sample_hardware(device_id=target_device, alive_workers=workers)
