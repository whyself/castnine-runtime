"""SQLite WAL database schema and connection management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE,
    request_hash TEXT NOT NULL,
    parent_run_id TEXT,
    status TEXT NOT NULL,
    workflow_json TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    error_json TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_status_created
    ON runs (status, created_at);

CREATE TABLE IF NOT EXISTS run_steps (
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    depends_on_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    model_id TEXT NOT NULL,
    implementation_id TEXT NOT NULL,
    backend_id TEXT NOT NULL,
    env_profile_id TEXT NOT NULL,
    worker_config_hash TEXT NOT NULL,
    instance_fingerprint TEXT NOT NULL,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    external_job_id TEXT,
    inputs_json TEXT,
    outputs_json TEXT,
    effective_params_json TEXT NOT NULL,
    error_json TEXT,
    queued_at TEXT,
    started_at TEXT,
    finished_at TEXT,
    PRIMARY KEY (run_id, step_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_run_steps_status
    ON run_steps (status, queued_at);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    artifact_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL,
    source_run_id TEXT,
    source_step_id TEXT,
    source_port TEXT,
    upstream_config_hash TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_artifacts_sha256
    ON artifacts (sha256);

CREATE INDEX IF NOT EXISTS idx_artifacts_source
    ON artifacts (source_run_id, source_step_id);

CREATE TABLE IF NOT EXISTS step_cache (
    cache_key TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    implementation_id TEXT NOT NULL,
    package_version TEXT NOT NULL,
    weight_revision TEXT NOT NULL,
    env_lock_hash TEXT NOT NULL,
    outputs_json TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    last_hit_at TEXT
);

CREATE TABLE IF NOT EXISTS execution_records (
    record_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    device_name TEXT NOT NULL,
    backend_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    package_version TEXT NOT NULL,
    implementation_id TEXT NOT NULL,
    weight_revision TEXT NOT NULL,
    env_lock_hash TEXT NOT NULL,
    instance_fingerprint TEXT NOT NULL,
    effective_params_json TEXT NOT NULL,
    output_hashes_json TEXT,
    status TEXT NOT NULL,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    cold_load_ms INTEGER,
    infer_ms INTEGER,
    transfer_ms INTEGER,
    peak_vram_mib INTEGER,
    peak_host_ram_mib INTEGER,
    quality_metrics_json TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_records_lookup
    ON execution_records (device_name, implementation_id, status, created_at);
"""


class Database:
    """Thread-safe SQLite WAL connection helper."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,  # explicit transaction control
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        return conn

    def init_schema(self) -> None:
        conn = self.connect()
        try:
            conn.executescript(SCHEMA_SQL)
            ver = conn.execute("PRAGMA user_version;").fetchone()[0]
            if ver < SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    @contextmanager
    def read_only(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()
