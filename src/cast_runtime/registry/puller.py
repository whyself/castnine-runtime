"""Shared local-file-locked resource puller used by both `cast pull` and main-service `pulling`."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx

from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import MissingResource, sha256_bytes, sha256_file, utc_now_iso
from cast_runtime.registry.registry import CapabilityRegistry

ProgressCallback = Callable[[str, int | None, int | None], None]
CancelCheck = Callable[[], bool]


@contextmanager
def file_lock(
    lock_path: Path,
    timeout_sec: float = 3600.0,
    cancel_check: CancelCheck | None = None,
) -> Iterator[None]:
    """Cross-platform advisory file lock (msvcrt on Windows, fcntl on POSIX)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    deadline = time.monotonic() + timeout_sec
    acquired = False
    try:
        while True:
            if cancel_check is not None and cancel_check():
                raise CastError(ErrorCode.CANCELLED, "Resource pull cancelled while waiting for lock.")
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise CastError(
                        ErrorCode.MISSING_RESOURCE,
                        f"Timed out waiting for resource lock: {lock_path.name}",
                    )
                time.sleep(0.2)
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _set_readonly(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass


def _find_venv_python(env_root: Path) -> Path:
    if os.name == "nt":
        return env_root / ".venv" / "Scripts" / "python.exe"
    return env_root / ".venv" / "bin" / "python"


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
        else:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
    except OSError:
        pass


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _run_cancellable_subprocess(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    progress_prefix: str | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> tuple[int, str, str]:
    """Run subprocess while continuously draining merged output to prevent Windows pipe deadlocks."""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=False,
        creationflags=creationflags,
    )
    chunks: list[str] = []
    last_emit = 0.0

    def _drain() -> None:
        nonlocal last_emit
        assert proc.stdout is not None
        buf = bytearray()
        while True:
            b = proc.stdout.read(256)
            if not b:
                break
            buf.extend(b)
            while True:
                cr = buf.find(b"\r")
                lf = buf.find(b"\n")
                if cr == -1 and lf == -1:
                    break
                if cr != -1 and (lf == -1 or cr < lf):
                    idx = cr
                else:
                    idx = lf
                raw_line = bytes(buf[:idx])
                del buf[: idx + 1]
                line = _ANSI_RE.sub("", raw_line.decode("utf-8", errors="replace")).strip()
                if not line:
                    continue
                chunks.append(line)
                now = time.monotonic()
                if progress_cb and (now - last_emit >= 0.25):
                    last_emit = now
                    label = f"{progress_prefix}: {line}" if progress_prefix else line
                    progress_cb(label[:140], None, None)
        if buf:
            tail = _ANSI_RE.sub("", bytes(buf).decode("utf-8", errors="replace")).strip()
            if tail:
                chunks.append(tail)

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()

    while proc.poll() is None:
        if cancel_check is not None and cancel_check():
            _kill_process_tree(proc)
            try:
                proc.wait(timeout=3.0)
            except Exception:
                pass
            reader.join(timeout=2.0)
            raise CastError(ErrorCode.CANCELLED, f"Cancelled during command: {' '.join(cmd[:3])}")
        time.sleep(0.15)

    reader.join(timeout=5.0)
    merged = "\n".join(chunks)
    return proc.returncode, merged, merged


class ResourcePuller:
    """Downloads locked weights into shared read-only cache and builds frozen uv isolated environments."""

    def __init__(self, config: RuntimeConfig, registry: CapabilityRegistry) -> None:
        self.config = config
        self.registry = registry
        self.config.ensure_data_dirs()

    def pull_target(
        self,
        target: str,
        *,
        backend: str | None = None,
        variant: str | None = None,
        verify_only: bool = False,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> dict[str, Any]:
        self.registry.refresh_readiness()
        # In verify_only mode, enumerate ALL bound resources (including already-present files) for real integrity check.
        resources = self.registry.resolve_pull_targets(
            target, backend=backend, variant=variant, include_ready=verify_only
        )
        result = self.pull_resources(
            resources,
            verify_only=verify_only,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        self.registry.refresh_readiness()
        return result

    def pull(
        self,
        resources: list[MissingResource],
        *,
        verify_only: bool = False,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> dict[str, Any]:
        return self.pull_resources(
            resources,
            verify_only=verify_only,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )

    def pull_resources(
        self,
        resources: list[MissingResource],
        *,
        verify_only: bool = False,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
        max_workers: int = 4,
    ) -> dict[str, Any]:
        if not resources:
            if progress_cb:
                progress_cb("Resource preparation complete", 0, 0)
            return {
                "verify_only": verify_only,
                "completed": [],
                "already_ready": [],
            }

        if cancel_check is not None and cancel_check():
            raise CastError(ErrorCode.CANCELLED, "Resource preparation cancelled.")

        for res in resources:
            if not verify_only and not res.pullable:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"Resource {res.resource_id!r} cannot be pulled automatically: {res.reason}",
                    details={"resource": res.model_dump(mode="json")},
                )
            if res.resource_type not in {"env_profile", "weight_file"}:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"Unsupported resource_type for pull: {res.resource_type!r}",
                )

        # Schedule env_profiles alongside small weight configs first so small assets finish immediately
        # while large weights and uv envs run concurrently under their independent local file locks.
        def _sort_key(res: MissingResource) -> tuple[int, int, str]:
            if res.resource_type == "env_profile":
                return (0, 0, res.resource_id)
            size = res.source.get("size_bytes")
            return (1, int(size) if isinstance(size, (int, float)) else 0, res.resource_id)

        ordered = sorted(resources, key=_sort_key)
        total_count = len(ordered)
        completed: list[str] = []
        skipped: list[str] = []
        done_count = 0
        cb_lock = threading.Lock()
        abort_event = threading.Event()

        def _safe_progress(msg: str, cur: int | None, tot: int | None) -> None:
            if progress_cb is None:
                return
            with cb_lock:
                progress_cb(msg, cur, tot)

        def _effective_cancel() -> bool:
            if abort_event.is_set():
                return True
            if cancel_check is not None and cancel_check():
                abort_event.set()
                return True
            return False

        _safe_progress(f"Preparing {total_count} resource(s)", 0, total_count)

        def _run_one(res: MissingResource) -> tuple[str, bool]:
            if _effective_cancel():
                raise CastError(ErrorCode.CANCELLED, "Resource preparation cancelled.")
            if res.resource_type == "env_profile":
                did_work = self._prepare_env_profile(
                    res,
                    verify_only=verify_only,
                    progress_cb=_safe_progress,
                    cancel_check=_effective_cancel,
                )
            else:
                did_work = self._prepare_weight_file(
                    res,
                    verify_only=verify_only,
                    progress_cb=_safe_progress,
                    cancel_check=_effective_cancel,
                )
            return res.resource_id, did_work

        worker_count = max(1, min(int(max_workers), total_count))
        first_error: Exception | None = None
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="cast-pull-res") as pool:
            future_map = {pool.submit(_run_one, res): res for res in ordered}
            for fut in as_completed(future_map):
                res = future_map[fut]
                try:
                    res_id, did_work = fut.result()
                    with cb_lock:
                        done_count += 1
                        if did_work:
                            completed.append(res_id)
                        else:
                            skipped.append(res_id)
                        if progress_cb is not None:
                            progress_cb(
                                f"Prepared {res.resource_type}: {res_id}",
                                done_count,
                                total_count,
                            )
                except Exception as exc:
                    abort_event.set()
                    if first_error is None:
                        first_error = exc
                    elif isinstance(first_error, CastError) and first_error.code == ErrorCode.CANCELLED:
                        # Prefer surfacing the underlying root failure over secondary sibling cancellation
                        if not (isinstance(exc, CastError) and exc.code == ErrorCode.CANCELLED):
                            first_error = exc

        if first_error is not None:
            raise first_error

        _safe_progress("Resource preparation complete", total_count, total_count)

        return {
            "verify_only": verify_only,
            "completed": completed,
            "already_ready": skipped,
        }

    def _prepare_weight_file(
        self,
        res: MissingResource,
        *,
        verify_only: bool,
        progress_cb: ProgressCallback | None,
        cancel_check: CancelCheck | None = None,
    ) -> bool:
        target_rel = res.target_path or res.resource_id
        dest = (self.config.weights_dir / target_rel).resolve()
        lock_name = f"weight_{sha256_bytes(target_rel.encode('utf-8'))[:16]}.lock"

        with file_lock(self.config.locks_dir / lock_name, cancel_check=cancel_check):
            expected_sha = res.source.get("sha256")
            expected_size = res.source.get("size_bytes")

            if dest.is_file():
                if expected_size is not None and dest.stat().st_size != int(expected_size):
                    raise CastError(
                        ErrorCode.MISSING_RESOURCE,
                        f"Existing weight file {target_rel!r} failed size_bytes verification.",
                        details={"expected": int(expected_size), "actual": dest.stat().st_size},
                    )
                if expected_sha:
                    actual = sha256_file(dest)
                    if actual.lower() != str(expected_sha).lower():
                        raise CastError(
                            ErrorCode.MISSING_RESOURCE,
                            f"Existing weight file {target_rel!r} failed sha256 verification.",
                            details={"expected": expected_sha, "actual": actual},
                        )
                return False

            if verify_only:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"Weight file {target_rel!r} is missing (verify-only mode).",
                )

            url = self._resolve_download_url(res.source)
            headers: dict[str, str] = {}
            source_info = res.source.get("source") or {}
            if source_info.get("type") == "huggingface":
                token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
                if token:
                    headers["Authorization"] = f"Bearer {token}"

            dest.parent.mkdir(parents=True, exist_ok=True)
            # Deterministic .part path under file_lock enables clean chunked HTTP Range resume.
            tmp_path = dest.parent / f".pull_{sha256_bytes(target_rel.encode('utf-8'))[:12]}.part"
            try:
                segment_bytes = 64 * 1024 * 1024  # 64 MiB per Range request avoids long-lived proxy resets
                max_retries_per_segment = 10
                total: int | None = int(expected_size) if expected_size else None
                downloaded = tmp_path.stat().st_size if tmp_path.is_file() else 0
                if total and downloaded > total:
                    tmp_path.unlink(missing_ok=True)
                    downloaded = 0

                if progress_cb:
                    progress_cb(f"Downloading {target_rel}", downloaded, total)

                last_emit = 0.0
                retries = 0
                use_chunked_range = bool(total and total > segment_bytes)
                http_client = httpx.Client(
                    follow_redirects=True,
                    timeout=httpx.Timeout(30.0, read=45.0),
                )
                try:
                    while total is None or downloaded < total:
                        if cancel_check is not None and cancel_check():
                            raise CastError(
                                ErrorCode.CANCELLED,
                                f"Cancelled while downloading weight {target_rel!r}.",
                            )
                        # Always trust actual on-disk bytes before requesting the next Range offset.
                        downloaded = tmp_path.stat().st_size if tmp_path.is_file() else 0
                        if total is not None and downloaded >= total:
                            break
                        req_headers = dict(headers)
                        if use_chunked_range and total is not None:
                            seg_end = min(total - 1, downloaded + segment_bytes - 1)
                            req_headers["Range"] = f"bytes={downloaded}-{seg_end}"
                        elif downloaded > 0:
                            req_headers["Range"] = f"bytes={downloaded}-"

                        before_seg = downloaded
                        try:
                            with http_client.stream("GET", url, headers=req_headers) as resp:
                                if resp.status_code == 416 and total and downloaded >= total:
                                    break
                                if resp.status_code >= 400:
                                    raise CastError(
                                        ErrorCode.MISSING_RESOURCE,
                                        f"Failed to download weight {target_rel!r} (HTTP {resp.status_code}).",
                                    )
                                if resp.status_code == 206:
                                    mode = "ab"
                                    content_range = resp.headers.get("content-range", "")
                                    if "/" in content_range:
                                        tail = content_range.rsplit("/", 1)[-1].strip()
                                        if tail.isdigit():
                                            total = int(tail)
                                    if not total:
                                        cl = int(resp.headers.get("content-length") or 0)
                                        if cl:
                                            total = downloaded + cl
                                else:
                                    # Server ignored Range: download full body in one stream
                                    use_chunked_range = False
                                    mode = "wb"
                                    downloaded = 0
                                    cl = int(resp.headers.get("content-length") or 0)
                                    if cl:
                                        total = cl

                                with tmp_path.open(mode) as f:
                                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                                        if cancel_check is not None and cancel_check():
                                            raise CastError(
                                                ErrorCode.CANCELLED,
                                                f"Cancelled while downloading weight {target_rel!r}.",
                                            )
                                        if chunk:
                                            f.write(chunk)
                                            downloaded += len(chunk)
                                            now = time.monotonic()
                                            if progress_cb and (
                                                now - last_emit >= 0.2 or (total and downloaded >= total)
                                            ):
                                                last_emit = now
                                                progress_cb(f"Downloading {target_rel}", downloaded, total)
                            if downloaded > before_seg:
                                retries = 0
                            if total is None:
                                break
                        except (
                            httpx.RemoteProtocolError,
                            httpx.ReadError,
                            httpx.ReadTimeout,
                            httpx.ConnectError,
                            httpx.ConnectTimeout,
                        ) as exc:
                            downloaded = tmp_path.stat().st_size if tmp_path.is_file() else 0
                            if downloaded > before_seg:
                                retries = 0
                            retries += 1
                            if retries > max_retries_per_segment:
                                raise CastError(
                                    ErrorCode.MISSING_RESOURCE,
                                    f"Download interrupted after {retries - 1} retries for {target_rel!r}: {exc}",
                                ) from exc
                            # Recycle client on transport errors so retries don't reuse a half-closed proxy socket.
                            http_client.close()
                            http_client = httpx.Client(
                                follow_redirects=True,
                                timeout=httpx.Timeout(30.0, read=45.0),
                            )
                            if progress_cb:
                                progress_cb(
                                    f"Resuming {target_rel} (retry {retries}/{max_retries_per_segment})",
                                    downloaded,
                                    total,
                                )
                            time.sleep(min(10.0, 1.5 * retries))
                finally:
                    http_client.close()

                if progress_cb and total:
                    progress_cb(f"Downloading {target_rel}", downloaded, total)

                if expected_size is not None:
                    actual_size = tmp_path.stat().st_size
                    if actual_size != int(expected_size):
                        raise CastError(
                            ErrorCode.MISSING_RESOURCE,
                            f"Downloaded weight {target_rel!r} size mismatch.",
                            details={"expected": int(expected_size), "actual": actual_size},
                        )

                if expected_sha:
                    if progress_cb:
                        progress_cb(f"Verifying sha256: {target_rel}", None, None)
                    actual = sha256_file(tmp_path)
                    if actual.lower() != str(expected_sha).lower():
                        raise CastError(
                            ErrorCode.MISSING_RESOURCE,
                            f"Downloaded weight {target_rel!r} sha256 mismatch.",
                            details={"expected": expected_sha, "actual": actual},
                        )

                os.replace(tmp_path, dest)
                _set_readonly(dest)
                return True
            except CastError as exc:
                # Keep .part on cancellation or transient network interruption so next pull resumes;
                # only delete when integrity verification fails.
                if "mismatch" in exc.message:
                    tmp_path.unlink(missing_ok=True)
                raise
            except Exception:
                raise

    @staticmethod
    def _resolve_download_url(meta: dict[str, Any]) -> str:
        source_info = meta.get("source") or {}
        stype = source_info.get("type")
        if stype == "direct_url":
            url = source_info.get("url")
            if not url:
                raise CastError(ErrorCode.MISSING_RESOURCE, "direct_url missing url")
            return str(url)
        if stype == "huggingface":
            repo_id = source_info.get("repo_id")
            revision = meta.get("revision")
            remote_path = meta.get("remote_path")
            endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
            return f"{endpoint}/{repo_id}/resolve/{revision}/{remote_path}"
        raise CastError(
            ErrorCode.MISSING_RESOURCE,
            f"Unsupported weight source type: {stype!r}",
        )

    def _prepare_env_profile(
        self,
        res: MissingResource,
        *,
        verify_only: bool,
        progress_cb: ProgressCallback | None,
        cancel_check: CancelCheck | None = None,
    ) -> bool:
        env_id = res.env_profile_id or res.resource_id
        env = self.registry.get_env_profile(env_id)
        if env is None:
            raise CastError(ErrorCode.NOT_FOUND, f"Unknown env_profile: {env_id!r}")

        env_root = self.config.envs_dir / env_id
        marker = env_root / ".ready.json"
        lock_name = f"env_{env_id}.lock"

        with file_lock(self.config.locks_dir / lock_name, cancel_check=cancel_check):
            # Re-check under lock
            if marker.is_file():
                try:
                    meta = json.loads(marker.read_text(encoding="utf-8"))
                    env_ok = (
                        meta.get("env_lock_hash") == env.env_lock_hash
                        and Path(meta.get("python_executable", "")).is_file()
                    )
                    if env_ok and env.engine_source:
                        eng_dir = Path(meta.get("engine_dir", ""))
                        env_ok = eng_dir.is_dir()
                    if env_ok:
                        return False
                except Exception:
                    pass

            if verify_only:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"Isolated environment {env_id!r} is not built or out of date (verify-only mode).",
                )

            src_pyproject = env.dir_path / env.pyproject_toml
            src_lock = env.dir_path / env.uv_lock
            if not src_pyproject.is_file() or not src_lock.is_file():
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"Environment template {env_id!r} is missing {env.pyproject_toml} or {env.uv_lock}.",
                )

            env_root.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_pyproject, env_root / "pyproject.toml")
            shutil.copy2(src_lock, env_root / "uv.lock")

            uv_bin = shutil.which("uv")
            if not uv_bin:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    "uv executable not found on PATH; install uv to build isolated environments.",
                )

            if progress_cb:
                progress_cb(f"Syncing frozen uv environment {env_id}", None, None)

            uv_env = dict(os.environ)
            uv_env.pop("VIRTUAL_ENV", None)
            uv_env.pop("CONDA_PREFIX", None)
            uv_env.setdefault("UV_HTTP_TIMEOUT", "300")
            uv_env.setdefault("UV_HTTP_RETRIES", "5")
            if "UV_CACHE_DIR" not in uv_env:
                uv_cache = self.config.data_dir / "uv-cache"
                uv_cache.mkdir(parents=True, exist_ok=True)
                uv_env["UV_CACHE_DIR"] = str(uv_cache)
            uv_env.setdefault("UV_PYTHON_INSTALL_DIR", str(self.config.data_dir / "uv-python"))

            cmd = [uv_bin, "sync", "--frozen", "--python", env.python_version, "--no-install-project"]
            returncode, stdout, stderr = _run_cancellable_subprocess(
                cmd,
                cwd=env_root,
                env=uv_env,
                progress_prefix=f"uv sync ({env_id})",
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )
            if returncode != 0:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"Failed to build uv environment {env_id!r}: {stderr.strip() or stdout.strip()}",
                )

            engine_dir: Path | None = None
            if env.engine_source:
                engine_dir = self._prepare_git_repo(
                    target_dir=env_root / "engine",
                    repo_url=str(env.engine_source["repo_url"]),
                    ref=str(env.engine_source["ref"]),
                    progress_cb=progress_cb,
                    cancel_check=cancel_check,
                )

            for plug in env.plugins:
                plug_name = str(plug.get("name") or Path(str(plug["repo_url"])).stem)
                if engine_dir is None:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Env profile {env_id!r} declares plugins without engine_source.",
                    )
                self._prepare_git_repo(
                    target_dir=engine_dir / "custom_nodes" / plug_name,
                    repo_url=str(plug["repo_url"]),
                    ref=str(plug["ref"]),
                    progress_cb=progress_cb,
                    cancel_check=cancel_check,
                )

            py_exe = _find_venv_python(env_root)
            if not py_exe.is_file():
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"Expected python executable missing after uv sync: {py_exe}",
                )

            meta = {
                "env_profile_id": env_id,
                "env_lock_hash": env.env_lock_hash,
                "python_executable": str(py_exe.resolve()),
                "engine_dir": str(engine_dir.resolve()) if engine_dir else "",
                "built_at": utc_now_iso(),
            }
            tmp_marker = env_root / ".ready.json.tmp"
            tmp_marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            os.replace(tmp_marker, marker)
            return True

    @staticmethod
    def _prepare_git_repo(
        *,
        target_dir: Path,
        repo_url: str,
        ref: str,
        progress_cb: ProgressCallback | None,
        cancel_check: CancelCheck | None = None,
    ) -> Path:
        git_bin = shutil.which("git")
        if not git_bin:
            raise CastError(
                ErrorCode.MISSING_RESOURCE,
                "git executable not found on PATH; required to checkout locked engine source.",
            )
        if progress_cb:
            progress_cb(f"Preparing git source {target_dir.name}@{ref}", None, None)

        if not (target_dir / ".git").exists():
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            rc, _out, err = _run_cancellable_subprocess(
                [git_bin, "clone", "--progress", "--no-checkout", repo_url, str(target_dir)],
                progress_prefix=f"git clone ({target_dir.name})",
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )
            if rc != 0:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"git clone failed for {repo_url}: {err.strip()}",
                )
        else:
            _run_cancellable_subprocess(
                [git_bin, "fetch", "--progress", "--tags", "origin"],
                cwd=target_dir,
                progress_prefix=f"git fetch ({target_dir.name})",
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )

        rc, _out, err = _run_cancellable_subprocess(
            [git_bin, "checkout", "--force", ref],
            cwd=target_dir,
            progress_prefix=f"git checkout ({target_dir.name})",
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        if rc != 0:
            raise CastError(
                ErrorCode.MISSING_RESOURCE,
                f"git checkout {ref!r} failed in {target_dir}: {err.strip()}",
            )
        return target_dir
