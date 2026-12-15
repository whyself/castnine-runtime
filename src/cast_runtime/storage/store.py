"""SQLite storage manager, content-addressed read-only artifact store, and GC helpers."""

from __future__ import annotations

import json
import os
import shutil
import stat
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode, ErrorPayload
from cast_runtime.models import (
    ArtifactKind,
    ArtifactRecord,
    ExecutionPlan,
    ExecutionRecord,
    NON_TERMINAL_RUN_STATUSES,
    RunRecord,
    RunStatus,
    StepCacheRecord,
    StepRecord,
    StepStatus,
    Workflow,
    canonical_json,
    new_id,
    sha256_file,
    sha256_json,
    utc_now_iso,
)
from cast_runtime.storage.db import Database

# Keys excluded from input artifact metadata when computing deterministic step cache keys.
_NON_COMPUTE_METADATA_KEYS: frozenset[str] = frozenset(
    {"created_at", "timestamp", "file_path", "path", "source_run_id", "source_step_id", "artifact_id"}
)


@dataclass
class PendingOutputArtifact:
    port: str
    local_path: Path
    kind: ArtifactKind
    artifact_type: str
    metadata: dict[str, Any]
    pinned: bool = False


def compute_step_cache_key(
    *,
    input_artifacts: dict[str, ArtifactRecord],
    model_id: str,
    implementation_id: str,
    package_version: str,
    weight_revision: str,
    env_lock_hash: str,
    config_or_template_hash: str,
    effective_params: dict[str, Any],
    device_name: str,
) -> str:
    """Authoritative step_cache key definition per docs/reference/storage-schema.md."""
    normalized_inputs: dict[str, dict[str, Any]] = {}
    for port in sorted(input_artifacts.keys()):
        art = input_artifacts[port]
        semantic_meta = {
            k: v for k, v in art.metadata.items() if k not in _NON_COMPUTE_METADATA_KEYS
        }
        normalized_inputs[port] = {
            "artifact_type": art.artifact_type,
            "sha256": art.sha256,
            "metadata": semantic_meta,
        }

    payload = {
        "inputs": normalized_inputs,
        "model_id": model_id,
        "implementation_id": implementation_id,
        "package_version": package_version,
        "weight_revision": weight_revision,
        "env_lock_hash": env_lock_hash,
        "config_or_template_hash": config_or_template_hash,
        "effective_params": effective_params,
        "device_name": device_name,
    }
    return sha256_json(payload)


def _set_readonly(path: Path) -> None:
    try:
        os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass


def _unlink_force(path: Path) -> None:
    if not path.exists():
        return
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    except OSError:
        pass
    path.unlink(missing_ok=True)


def _rmtree_force(path: Path) -> None:
    if not path.exists():
        return

    def _onerror(func: Any, target: str, _exc: Any) -> None:
        try:
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            func(target)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_onerror)


class StorageManager:
    """Unified persistence layer for runs, steps, content-addressed artifacts, cache, and records."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.config.ensure_data_dirs()
        self.db = Database(config.db_path)
        self.publish_lock = threading.RLock()

    # ------------------------------------------------------------------
    # Content-addressed read-only artifact physical storage
    # ------------------------------------------------------------------

    def resolve_artifact_path(self, artifact: ArtifactRecord) -> Path:
        return (self.config.artifacts_dir / artifact.file_path).resolve()

    def _store_physical_file(self, src_path: Path, suffix: str | None = None) -> tuple[str, str, int]:
        """Deduplicate by sha256 and place into read-only content-addressed store."""
        if not src_path.is_file():
            raise CastError(
                ErrorCode.INVALID_OUTPUT,
                f"Candidate artifact file does not exist: {src_path}",
            )
        digest = sha256_file(src_path)
        size_bytes = src_path.stat().st_size
        ext = (suffix if suffix is not None else src_path.suffix).lower()
        rel_path = f"{digest[:2]}/{digest}{ext}"
        dest = self.config.artifacts_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)

        if dest.exists():
            # Verify existing deduplicated file integrity; self-heal atomically if corrupted on disk.
            if dest.stat().st_size == size_bytes and sha256_file(dest) == digest:
                return rel_path, digest, size_bytes

        tmp_dest = dest.parent / f".tmp_{new_id('art')}_{digest[:8]}{ext}"
        shutil.copy2(src_path, tmp_dest)
        try:
            if dest.exists():
                try:
                    os.chmod(dest, stat.S_IWRITE | stat.S_IREAD)
                except OSError:
                    pass
            os.replace(tmp_dest, dest)
            _set_readonly(dest)
        except OSError:
            _unlink_force(tmp_dest)
            raise
        return rel_path, digest, size_bytes

    def store_uploaded_artifact(
        self,
        *,
        src_path: Path,
        kind: ArtifactKind | str,
        artifact_type: str | None = None,
        metadata: dict[str, Any],
        pinned: bool = False,
        suffix: str | None = None,
    ) -> ArtifactRecord:
        kind_enum = ArtifactKind(kind) if not isinstance(kind, ArtifactKind) else kind
        art_type = artifact_type or kind_enum.value
        artifact_id = new_id("art")
        now = utc_now_iso()

        with self.publish_lock:
            rel_path, digest, size_bytes = self._store_physical_file(src_path, suffix=suffix)
            record = ArtifactRecord(
                artifact_id=artifact_id,
                kind=kind_enum,
                artifact_type=art_type,
                file_path=rel_path,
                sha256=digest,
                size_bytes=size_bytes,
                pinned=pinned,
                metadata=metadata,
                created_at=now,
            )
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO artifacts (
                        artifact_id, kind, artifact_type, file_path, sha256,
                        size_bytes, pinned, metadata_json,
                        source_run_id, source_step_id, source_port,
                        upstream_config_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.artifact_id,
                        record.kind.value,
                        record.artifact_type,
                        record.file_path,
                        record.sha256,
                        record.size_bytes,
                        1 if record.pinned else 0,
                        canonical_json(record.metadata),
                        None,
                        None,
                        None,
                        None,
                        record.created_at,
                    ),
                )
            return record

    def publish_step_outputs(
        self,
        *,
        run_id: str,
        step_id: str,
        pending_outputs: list[PendingOutputArtifact],
        upstream_config_hash: str | None = None,
        cache_entry: StepCacheRecord | None = None,
        execution_record: ExecutionRecord | None = None,
        finished_at: str | None = None,
    ) -> dict[str, ArtifactRecord]:
        """Atomically publish all verified outputs of a step in a single SQLite transaction."""
        now = finished_at or utc_now_iso()
        with self.publish_lock:
            staged: dict[str, ArtifactRecord] = {}
            for item in pending_outputs:
                rel_path, digest, size_bytes = self._store_physical_file(item.local_path)
                staged[item.port] = ArtifactRecord(
                    artifact_id=new_id("art"),
                    kind=item.kind,
                    artifact_type=item.artifact_type,
                    file_path=rel_path,
                    sha256=digest,
                    size_bytes=size_bytes,
                    pinned=item.pinned,
                    metadata=item.metadata,
                    source_run_id=run_id,
                    source_step_id=step_id,
                    source_port=item.port,
                    upstream_config_hash=upstream_config_hash,
                    created_at=now,
                )

            outputs_map = {port: rec.artifact_id for port, rec in staged.items()}
            output_hashes = {port: rec.sha256 for port, rec in staged.items()}

            with self.db.transaction() as conn:
                for rec in staged.values():
                    conn.execute(
                        """
                        INSERT INTO artifacts (
                            artifact_id, kind, artifact_type, file_path, sha256,
                            size_bytes, pinned, metadata_json,
                            source_run_id, source_step_id, source_port,
                            upstream_config_hash, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.artifact_id,
                            rec.kind.value,
                            rec.artifact_type,
                            rec.file_path,
                            rec.sha256,
                            rec.size_bytes,
                            1 if rec.pinned else 0,
                            canonical_json(rec.metadata),
                            rec.source_run_id,
                            rec.source_step_id,
                            rec.source_port,
                            rec.upstream_config_hash,
                            rec.created_at,
                        ),
                    )

                conn.execute(
                    """
                    UPDATE run_steps
                    SET status = ?, cache_hit = 0, outputs_json = ?, error_json = NULL, finished_at = ?
                    WHERE run_id = ? AND step_id = ?
                    """,
                    (
                        StepStatus.SUCCEEDED.value,
                        canonical_json(outputs_map),
                        now,
                        run_id,
                        step_id,
                    ),
                )

                if cache_entry is not None:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO step_cache (
                            cache_key, model_id, implementation_id, package_version,
                            weight_revision, env_lock_hash, outputs_json,
                            hit_count, created_at, last_hit_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cache_entry.cache_key,
                            cache_entry.model_id,
                            cache_entry.implementation_id,
                            cache_entry.package_version,
                            cache_entry.weight_revision,
                            cache_entry.env_lock_hash,
                            canonical_json(outputs_map),
                            cache_entry.hit_count,
                            cache_entry.created_at or now,
                            cache_entry.last_hit_at,
                        ),
                    )

                if execution_record is not None:
                    rec_to_save = execution_record.model_copy(
                        update={"output_hashes": output_hashes}
                    )
                    self._insert_execution_record_conn(conn, rec_to_save)

            return staged

    def get_artifact(self, artifact_id: str) -> ArtifactRecord | None:
        with self.db.read_only() as conn:
            row = conn.execute(
                "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
            return self._row_to_artifact(row) if row else None

    def require_artifact(self, artifact_id: str) -> ArtifactRecord:
        art = self.get_artifact(artifact_id)
        if art is None:
            raise CastError(
                ErrorCode.NOT_FOUND,
                f"Artifact not found: {artifact_id}",
                details={"artifact_id": artifact_id},
            )
        return art

    def list_artifacts(self, limit: int = 200) -> list[ArtifactRecord]:
        with self.db.read_only() as conn:
            rows = conn.execute(
                "SELECT * FROM artifacts ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_artifact(r) for r in rows]

    def pin_artifact(self, artifact_id: str, pinned: bool = True) -> ArtifactRecord:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE artifacts SET pinned = ? WHERE artifact_id = ?",
                (1 if pinned else 0, artifact_id),
            )
            if cur.rowcount == 0:
                raise CastError(
                    ErrorCode.NOT_FOUND,
                    f"Artifact not found: {artifact_id}",
                )
        return self.require_artifact(artifact_id)

    def verify_artifact_integrity(self, artifact_id: str) -> tuple[bool, ArtifactRecord | None, str]:
        art = self.get_artifact(artifact_id)
        if art is None:
            return False, None, f"Artifact {artifact_id} not found in catalog"
        path = self.resolve_artifact_path(art)
        if not path.is_file():
            return False, art, f"Artifact file missing on disk: {art.file_path}"
        actual_sha = sha256_file(path)
        if actual_sha != art.sha256:
            return False, art, f"Artifact sha256 mismatch: expected {art.sha256}, got {actual_sha}"
        return True, art, ""

    # ------------------------------------------------------------------
    # Runs & Run Steps CRUD
    # ------------------------------------------------------------------

    def create_run(
        self,
        *,
        workflow: Workflow,
        plan: ExecutionPlan,
        initial_status: RunStatus,
        request_hash: str,
        idempotency_key: str | None = None,
        parent_run_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[RunRecord, bool]:
        """Create a run + all run_steps atomically. Returns (RunRecord, created)."""
        now = utc_now_iso()
        rid = run_id or new_id("run")

        with self.db.transaction() as conn:
            if idempotency_key is not None:
                existing = conn.execute(
                    "SELECT * FROM runs WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if existing is not None:
                    if existing["request_hash"] != request_hash:
                        raise CastError(
                            ErrorCode.IDEMPOTENCY_CONFLICT,
                            "Idempotency-Key already used with a different request payload.",
                            details={"idempotency_key": idempotency_key},
                        )
                    return self._load_run_conn(conn, existing["run_id"]), False

            stored_workflow = workflow.with_assigned_workflow_id()
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, idempotency_key, request_hash, parent_run_id, status,
                    workflow_json, plan_json, error_json, created_at, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, NULL)
                """,
                (
                    rid,
                    idempotency_key,
                    request_hash,
                    parent_run_id,
                    initial_status.value,
                    canonical_json(stored_workflow.model_dump(mode="json")),
                    canonical_json(plan.model_dump(mode="json")),
                    now,
                ),
            )

            for step in plan.steps:
                # Per storage-schema.md: pulling -> all steps pending with null inputs_json/queued_at;
                # queued -> steps with no predecessors resolve direct inputs and enter ready.
                if initial_status == RunStatus.QUEUED and not step.depends_on:
                    step_status = StepStatus.READY
                    direct_inputs: dict[str, str] = {}
                    for port, val in step.inputs.items():
                        if isinstance(val, str):
                            direct_inputs[port] = val
                    inputs_json: str | None = canonical_json(direct_inputs)
                    queued_at: str | None = now
                else:
                    step_status = StepStatus.PENDING
                    inputs_json = None
                    queued_at = None

                conn.execute(
                    """
                    INSERT INTO run_steps (
                        run_id, step_id, depends_on_json, status,
                        model_id, implementation_id, backend_id, env_profile_id,
                        worker_config_hash, instance_fingerprint, cache_hit,
                        external_job_id, inputs_json, outputs_json,
                        effective_params_json, error_json,
                        queued_at, started_at, finished_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, NULL, ?, NULL, ?, NULL, NULL)
                    """,
                    (
                        rid,
                        step.step_id,
                        canonical_json(step.depends_on),
                        step_status.value,
                        step.model_id,
                        step.implementation_id,
                        step.backend_id,
                        step.env_profile_id,
                        step.worker_config_hash,
                        step.instance_fingerprint,
                        inputs_json,
                        canonical_json(step.effective_params),
                        queued_at,
                    ),
                )

            return self._load_run_conn(conn, rid), True

    def get_run(self, run_id: str) -> RunRecord | None:
        with self.db.read_only() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            return self._load_run_conn(conn, run_id)

    def require_run(self, run_id: str) -> RunRecord:
        run = self.get_run(run_id)
        if run is None:
            raise CastError(
                ErrorCode.NOT_FOUND,
                f"Run not found: {run_id}",
                details={"run_id": run_id},
            )
        return run

    def list_runs(
        self,
        *,
        statuses: list[RunStatus] | None = None,
        limit: int = 100,
    ) -> list[RunRecord]:
        with self.db.read_only() as conn:
            if statuses:
                placeholders = ",".join("?" for _ in statuses)
                rows = conn.execute(
                    f"SELECT run_id FROM runs WHERE status IN ({placeholders}) ORDER BY created_at ASC LIMIT ?",
                    (*[s.value for s in statuses], limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT run_id FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            return [self._load_run_conn(conn, r["run_id"]) for r in rows]

    def update_run(
        self,
        run_id: str,
        *,
        status: RunStatus | None = None,
        error: ErrorPayload | None = None,
        clear_error: bool = False,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> RunRecord:
        sets: list[str] = []
        vals: list[Any] = []
        if status is not None:
            sets.append("status = ?")
            vals.append(status.value)
        if clear_error:
            sets.append("error_json = NULL")
        elif error is not None:
            sets.append("error_json = ?")
            vals.append(canonical_json(error.model_dump(mode="json")))
        if started_at is not None:
            sets.append("started_at = COALESCE(started_at, ?)")
            vals.append(started_at)
        if finished_at is not None:
            sets.append("finished_at = ?")
            vals.append(finished_at)

        if sets:
            vals.append(run_id)
            with self.db.transaction() as conn:
                conn.execute(f"UPDATE runs SET {', '.join(sets)} WHERE run_id = ?", vals)
        return self.require_run(run_id)

    def get_step(self, run_id: str, step_id: str) -> StepRecord | None:
        with self.db.read_only() as conn:
            row = conn.execute(
                "SELECT * FROM run_steps WHERE run_id = ? AND step_id = ?",
                (run_id, step_id),
            ).fetchone()
            return self._row_to_step(row) if row else None

    def list_steps(self, run_id: str) -> list[StepRecord]:
        with self.db.read_only() as conn:
            rows = conn.execute(
                "SELECT * FROM run_steps WHERE run_id = ? ORDER BY rowid ASC", (run_id,)
            ).fetchall()
            return [self._row_to_step(r) for r in rows]

    def list_steps_by_status(self, statuses: list[StepStatus]) -> list[StepRecord]:
        if not statuses:
            return []
        placeholders = ",".join("?" for _ in statuses)
        with self.db.read_only() as conn:
            rows = conn.execute(
                f"SELECT * FROM run_steps WHERE status IN ({placeholders}) ORDER BY queued_at ASC, rowid ASC",
                [s.value for s in statuses],
            ).fetchall()
            return [self._row_to_step(r) for r in rows]

    def update_step(
        self,
        run_id: str,
        step_id: str,
        *,
        status: StepStatus | None = None,
        cache_hit: bool | None = None,
        external_job_id: str | None = None,
        inputs: dict[str, str] | None = None,
        outputs: dict[str, str] | None = None,
        error: ErrorPayload | None = None,
        clear_error: bool = False,
        queued_at: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> StepRecord:
        sets: list[str] = []
        vals: list[Any] = []
        if status is not None:
            sets.append("status = ?")
            vals.append(status.value)
        if cache_hit is not None:
            sets.append("cache_hit = ?")
            vals.append(1 if cache_hit else 0)
        if external_job_id is not None:
            sets.append("external_job_id = ?")
            vals.append(external_job_id)
        if inputs is not None:
            sets.append("inputs_json = ?")
            vals.append(canonical_json(inputs))
        if outputs is not None:
            sets.append("outputs_json = ?")
            vals.append(canonical_json(outputs))
        if clear_error:
            sets.append("error_json = NULL")
        elif error is not None:
            sets.append("error_json = ?")
            vals.append(canonical_json(error.model_dump(mode="json")))
        if queued_at is not None:
            sets.append("queued_at = COALESCE(queued_at, ?)")
            vals.append(queued_at)
        if started_at is not None:
            sets.append("started_at = COALESCE(started_at, ?)")
            vals.append(started_at)
        if finished_at is not None:
            sets.append("finished_at = ?")
            vals.append(finished_at)

        if sets:
            vals.extend([run_id, step_id])
            with self.db.transaction() as conn:
                conn.execute(
                    f"UPDATE run_steps SET {', '.join(sets)} WHERE run_id = ? AND step_id = ?",
                    vals,
                )
        step = self.get_step(run_id, step_id)
        if step is None:
            raise CastError(
                ErrorCode.NOT_FOUND,
                f"Step {step_id!r} not found in run {run_id!r}",
            )
        return step

    # ------------------------------------------------------------------
    # step_cache CRUD
    # ------------------------------------------------------------------

    def get_step_cache(self, cache_key: str) -> StepCacheRecord | None:
        with self.db.read_only() as conn:
            row = conn.execute(
                "SELECT * FROM step_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            return self._row_to_step_cache(row) if row else None

    def put_step_cache(self, entry: StepCacheRecord) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO step_cache (
                    cache_key, model_id, implementation_id, package_version,
                    weight_revision, env_lock_hash, outputs_json,
                    hit_count, created_at, last_hit_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.cache_key,
                    entry.model_id,
                    entry.implementation_id,
                    entry.package_version,
                    entry.weight_revision,
                    entry.env_lock_hash,
                    canonical_json(entry.outputs),
                    entry.hit_count,
                    entry.created_at,
                    entry.last_hit_at,
                ),
            )

    def record_cache_hit(self, cache_key: str) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE step_cache
                SET hit_count = hit_count + 1, last_hit_at = ?
                WHERE cache_key = ?
                """,
                (now, cache_key),
            )

    def delete_step_cache(self, cache_key: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM step_cache WHERE cache_key = ?", (cache_key,))

    # ------------------------------------------------------------------
    # execution_records CRUD
    # ------------------------------------------------------------------

    def insert_execution_record(self, record: ExecutionRecord) -> None:
        with self.db.transaction() as conn:
            self._insert_execution_record_conn(conn, record)

    def _insert_execution_record_conn(self, conn: Any, record: ExecutionRecord) -> None:
        conn.execute(
            """
            INSERT INTO execution_records (
                record_id, run_id, step_id, device_name, backend_id,
                model_id, package_version, implementation_id, weight_revision,
                env_lock_hash, instance_fingerprint, effective_params_json,
                output_hashes_json, status, cache_hit, cold_load_ms, infer_ms,
                transfer_ms, peak_vram_mib, peak_host_ram_mib,
                quality_metrics_json, error_code, error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.record_id,
                record.run_id,
                record.step_id,
                record.device_name,
                record.backend_id,
                record.model_id,
                record.package_version,
                record.implementation_id,
                record.weight_revision,
                record.env_lock_hash,
                record.instance_fingerprint,
                canonical_json(record.effective_params),
                canonical_json(record.output_hashes) if record.output_hashes is not None else None,
                record.status,
                1 if record.cache_hit else 0,
                record.cold_load_ms,
                record.infer_ms,
                record.transfer_ms,
                record.peak_vram_mib,
                record.peak_host_ram_mib,
                canonical_json(record.quality_metrics) if record.quality_metrics is not None else None,
                record.error_code,
                record.error_message,
                record.created_at,
            ),
        )

    def list_execution_records(
        self,
        *,
        device_name: str | None = None,
        implementation_id: str | None = None,
        run_id: str | None = None,
        limit: int = 100,
    ) -> list[ExecutionRecord]:
        clauses: list[str] = []
        vals: list[Any] = []
        if device_name is not None:
            clauses.append("device_name = ?")
            vals.append(device_name)
        if implementation_id is not None:
            clauses.append("implementation_id = ?")
            vals.append(implementation_id)
        if run_id is not None:
            clauses.append("run_id = ?")
            vals.append(run_id)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        vals.append(limit)
        with self.db.read_only() as conn:
            rows = conn.execute(
                f"SELECT * FROM execution_records {where} ORDER BY created_at DESC LIMIT ?",
                vals,
            ).fetchall()
            return [self._row_to_execution_record(r) for r in rows]

    # ------------------------------------------------------------------
    # GC root scanning, pruning & orphan cleanup (under publish_lock)
    # ------------------------------------------------------------------

    def collect_protected_artifact_ids(self) -> set[str]:
        """Collect all artifact_ids referenced by non-terminal runs or pinned=1."""
        protected: set[str] = set()
        non_terminal = [s.value for s in NON_TERMINAL_RUN_STATUSES]
        placeholders = ",".join("?" for _ in non_terminal)

        with self.db.read_only() as conn:
            # 1. Pinned artifacts
            for row in conn.execute("SELECT artifact_id FROM artifacts WHERE pinned = 1"):
                protected.add(row["artifact_id"])

            # 2. Direct inputs inside immutable plan_json & nested workflow_json of non-terminal runs
            run_rows = conn.execute(
                f"SELECT run_id, workflow_json, plan_json FROM runs WHERE status IN ({placeholders})",
                non_terminal,
            ).fetchall()
            active_run_ids: list[str] = []

            def _scan_workflow_steps(steps: Any) -> None:
                if not isinstance(steps, list):
                    return
                for step in steps:
                    if not isinstance(step, dict):
                        continue
                    for val in (step.get("inputs") or {}).values():
                        if isinstance(val, str):
                            protected.add(val)
                    if isinstance(step.get("steps"), list):
                        _scan_workflow_steps(step["steps"])

            for row in run_rows:
                active_run_ids.append(row["run_id"])
                wf = json.loads(row["workflow_json"])
                _scan_workflow_steps(wf.get("steps"))
                if row["plan_json"]:
                    plan = json.loads(row["plan_json"])
                    for pstep in plan.get("steps") or []:
                        if isinstance(pstep, dict):
                            for val in (pstep.get("inputs") or {}).values():
                                if isinstance(val, str):
                                    protected.add(val)

            # 3. Resolved inputs_json & published outputs_json in run_steps of non-terminal runs
            if active_run_ids:
                r_placeholders = ",".join("?" for _ in active_run_ids)
                step_rows = conn.execute(
                    f"SELECT inputs_json, outputs_json FROM run_steps WHERE run_id IN ({r_placeholders})",
                    active_run_ids,
                ).fetchall()
                for row in step_rows:
                    for col in ("inputs_json", "outputs_json"):
                        raw = row[col]
                        if raw:
                            mapping = json.loads(raw)
                            if isinstance(mapping, dict):
                                for aid in mapping.values():
                                    if isinstance(aid, str):
                                        protected.add(aid)

        return protected

    def run_gc(
        self,
        *,
        max_age_days: float | None = None,
        max_size_bytes: int | None = None,
        dry_run: bool = False,
        active_temp_dirs: set[Path] | None = None,
    ) -> dict[str, Any]:
        """Collect unreferenced expired artifacts, prune stale step_cache, orphans, and stale temp dirs."""
        active_temps = {p.resolve() for p in (active_temp_dirs or set())}
        cutoff_iso: str | None = None
        if max_age_days is not None:
            cutoff_dt = datetime.now(timezone.utc) - timedelta(days=max_age_days)
            cutoff_iso = cutoff_dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")

        with self.publish_lock:
            protected = self.collect_protected_artifact_ids()
            with self.db.read_only() as conn:
                all_artifacts = [
                    self._row_to_artifact(r)
                    for r in conn.execute("SELECT * FROM artifacts ORDER BY created_at ASC").fetchall()
                ]

            to_delete: list[ArtifactRecord] = []
            kept: list[ArtifactRecord] = []
            for art in all_artifacts:
                if art.artifact_id in protected:
                    kept.append(art)
                    continue
                if cutoff_iso is not None and art.created_at < cutoff_iso:
                    to_delete.append(art)
                else:
                    kept.append(art)

            # Enforce max_size_bytes on remaining unprotected artifacts (oldest first)
            if max_size_bytes is not None:
                # Count unique physical file sizes currently retained
                remaining_files: dict[str, int] = {}
                for art in kept:
                    remaining_files[art.file_path] = art.size_bytes
                total_size = sum(remaining_files.values())
                if total_size > max_size_bytes:
                    still_kept: list[ArtifactRecord] = []
                    # Track file_path reference counts among kept artifacts
                    ref_counts: dict[str, int] = {}
                    for art in kept:
                        ref_counts[art.file_path] = ref_counts.get(art.file_path, 0) + 1
                    for art in kept:
                        if total_size > max_size_bytes and art.artifact_id not in protected:
                            to_delete.append(art)
                            ref_counts[art.file_path] -= 1
                            if ref_counts[art.file_path] == 0:
                                total_size -= art.size_bytes
                        else:
                            still_kept.append(art)
                    kept = still_kept

            delete_ids = {a.artifact_id for a in to_delete}
            kept_file_paths = {a.file_path for a in kept}
            phys_to_remove: list[Path] = []
            reclaimed_bytes = 0

            seen_phys: set[str] = set()
            for art in to_delete:
                if art.file_path not in kept_file_paths and art.file_path not in seen_phys:
                    seen_phys.add(art.file_path)
                    p = self.resolve_artifact_path(art)
                    if p.exists():
                        phys_to_remove.append(p)
                        reclaimed_bytes += p.stat().st_size

            # Identify orphan physical files under artifacts_dir not referenced by any kept artifact
            orphan_files: list[Path] = []
            if self.config.artifacts_dir.exists():
                for root, _dirs, files in os.walk(self.config.artifacts_dir):
                    for fname in files:
                        fpath = Path(root) / fname
                        rel = fpath.relative_to(self.config.artifacts_dir).as_posix()
                        if rel not in kept_file_paths and rel not in seen_phys:
                            orphan_files.append(fpath)
                            reclaimed_bytes += fpath.stat().st_size

            # Identify stale temporary directories (never touch temp_dir / "workers")
            stale_temps: list[Path] = []
            if self.config.temp_dir.exists():
                steps_dir = self.config.temp_dir / "steps"
                if steps_dir.is_dir():
                    for child in steps_dir.iterdir():
                        if child.resolve() not in active_temps:
                            stale_temps.append(child)
                uploads_dir = self.config.temp_dir / "uploads"
                if uploads_dir.is_dir():
                    for child in uploads_dir.iterdir():
                        if child.resolve() not in active_temps:
                            stale_temps.append(child)
                for child in self.config.temp_dir.iterdir():
                    if child.name in ("workers", "steps", "uploads"):
                        continue
                    if child.resolve() not in active_temps:
                        stale_temps.append(child)

            pruned_cache_keys: list[str] = []
            with self.db.read_only() as conn:
                existing_kept_ids = {a.artifact_id for a in kept}
                for row in conn.execute("SELECT cache_key, outputs_json FROM step_cache"):
                    outputs = json.loads(row["outputs_json"])
                    if any(
                        aid in delete_ids or aid not in existing_kept_ids
                        for aid in outputs.values()
                    ):
                        pruned_cache_keys.append(row["cache_key"])

            deleted_temp_count = len(stale_temps)
            if not dry_run:
                if delete_ids or pruned_cache_keys:
                    with self.db.transaction() as conn:
                        for aid in delete_ids:
                            conn.execute("DELETE FROM artifacts WHERE artifact_id = ?", (aid,))
                        for ck in pruned_cache_keys:
                            conn.execute("DELETE FROM step_cache WHERE cache_key = ?", (ck,))
                for p in phys_to_remove:
                    _unlink_force(p)
                for p in orphan_files:
                    _unlink_force(p)
                deleted_temp_count = 0
                for p in stale_temps:
                    try:
                        if p.is_dir():
                            _rmtree_force(p)
                        else:
                            _unlink_force(p)
                        if not p.exists():
                            deleted_temp_count += 1
                    except (PermissionError, OSError):
                        continue

            return {
                "dry_run": dry_run,
                "deleted_artifacts": len(delete_ids),
                "deleted_physical_files": len(phys_to_remove),
                "deleted_orphan_files": len(orphan_files),
                "deleted_temp_entries": deleted_temp_count,
                "pruned_cache_entries": len(pruned_cache_keys),
                "reclaimed_bytes": reclaimed_bytes,
            }

    # ------------------------------------------------------------------
    # Row deserializers
    # ------------------------------------------------------------------

    def _load_run_conn(self, conn: Any, run_id: str) -> RunRecord:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        step_rows = conn.execute(
            "SELECT * FROM run_steps WHERE run_id = ? ORDER BY rowid ASC", (run_id,)
        ).fetchall()
        return RunRecord(
            run_id=row["run_id"],
            idempotency_key=row["idempotency_key"],
            request_hash=row["request_hash"],
            parent_run_id=row["parent_run_id"],
            status=RunStatus(row["status"]),
            workflow=Workflow.model_validate_json(row["workflow_json"]),
            plan=ExecutionPlan.model_validate_json(row["plan_json"]),
            error=ErrorPayload.model_validate_json(row["error_json"])
            if row["error_json"]
            else None,
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            steps=[self._row_to_step(sr) for sr in step_rows],
        )

    @staticmethod
    def _row_to_step(row: Any) -> StepRecord:
        return StepRecord(
            run_id=row["run_id"],
            step_id=row["step_id"],
            depends_on=json.loads(row["depends_on_json"]),
            status=StepStatus(row["status"]),
            model_id=row["model_id"],
            implementation_id=row["implementation_id"],
            backend_id=row["backend_id"],
            env_profile_id=row["env_profile_id"],
            worker_config_hash=row["worker_config_hash"],
            instance_fingerprint=row["instance_fingerprint"],
            cache_hit=bool(row["cache_hit"]),
            external_job_id=row["external_job_id"],
            inputs=json.loads(row["inputs_json"]) if row["inputs_json"] is not None else None,
            outputs=json.loads(row["outputs_json"]) if row["outputs_json"] is not None else None,
            effective_params=json.loads(row["effective_params_json"]),
            error=ErrorPayload.model_validate_json(row["error_json"])
            if row["error_json"]
            else None,
            queued_at=row["queued_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    @staticmethod
    def _row_to_artifact(row: Any) -> ArtifactRecord:
        return ArtifactRecord(
            artifact_id=row["artifact_id"],
            kind=ArtifactKind(row["kind"]),
            artifact_type=row["artifact_type"],
            file_path=row["file_path"],
            sha256=row["sha256"],
            size_bytes=row["size_bytes"],
            pinned=bool(row["pinned"]),
            metadata=json.loads(row["metadata_json"]),
            source_run_id=row["source_run_id"],
            source_step_id=row["source_step_id"],
            source_port=row["source_port"],
            upstream_config_hash=row["upstream_config_hash"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_step_cache(row: Any) -> StepCacheRecord:
        return StepCacheRecord(
            cache_key=row["cache_key"],
            model_id=row["model_id"],
            implementation_id=row["implementation_id"],
            package_version=row["package_version"],
            weight_revision=row["weight_revision"],
            env_lock_hash=row["env_lock_hash"],
            outputs=json.loads(row["outputs_json"]),
            hit_count=row["hit_count"],
            created_at=row["created_at"],
            last_hit_at=row["last_hit_at"],
        )

    @staticmethod
    def _row_to_execution_record(row: Any) -> ExecutionRecord:
        return ExecutionRecord(
            record_id=row["record_id"],
            run_id=row["run_id"],
            step_id=row["step_id"],
            device_name=row["device_name"],
            backend_id=row["backend_id"],
            model_id=row["model_id"],
            package_version=row["package_version"],
            implementation_id=row["implementation_id"],
            weight_revision=row["weight_revision"],
            env_lock_hash=row["env_lock_hash"],
            instance_fingerprint=row["instance_fingerprint"],
            effective_params=json.loads(row["effective_params_json"]),
            output_hashes=json.loads(row["output_hashes_json"])
            if row["output_hashes_json"]
            else None,
            status=row["status"],
            cache_hit=bool(row["cache_hit"]),
            cold_load_ms=row["cold_load_ms"],
            infer_ms=row["infer_ms"],
            transfer_ms=row["transfer_ms"],
            peak_vram_mib=row["peak_vram_mib"],
            peak_host_ram_mib=row["peak_host_ram_mib"],
            quality_metrics=json.loads(row["quality_metrics_json"])
            if row["quality_metrics_json"]
            else None,
            error_code=row["error_code"],
            error_message=row["error_message"],
            created_at=row["created_at"],
        )
