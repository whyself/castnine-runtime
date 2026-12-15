"""Tests for SQLite schema, content-addressed artifacts, atomic publish, and GC root scanning."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from cast_runtime.config import RuntimeConfig
from cast_runtime.models import (
    ArtifactKind,
    ExecutionRecord,
    RunStatus,
    StepCacheRecord,
    StepKind,
    StepSpec,
    StepStatus,
    Workflow,
    utc_now_iso,
)
from cast_runtime.planner.planner import Planner
from cast_runtime.registry.registry import CapabilityRegistry
from cast_runtime.storage.store import PendingOutputArtifact, StorageManager, compute_step_cache_key
from tests.conftest import make_test_png


def test_sqlite_wal_schema_and_nullable_fields_before_ready(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    cfg, storage, registry = ready_env

    # Verify WAL mode and all 5 tables + required indexes exist
    conn = sqlite3.connect(str(cfg.db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"runs", "run_steps", "artifacts", "step_cache", "execution_records"}.issubset(tables)

        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert {
            "idx_runs_status_created",
            "idx_run_steps_status",
            "idx_artifacts_sha256",
            "idx_artifacts_source",
            "idx_records_lookup",
        }.issubset(indexes)
    finally:
        conn.close()

    # Verify nullable inputs_json / queued_at for pulling & pending downstream steps
    planner = Planner(registry, storage=storage)
    wf = Workflow(
        auto_pull=True,
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "sun", "seed": 1},
            ),
            StepSpec(
                step_id="sr",
                kind=StepKind.MODEL,
                model="realesrgan-x2plus",
                operation="upscale",
                inputs={"image": {"from": "gen.image"}},
            ),
        ],
    )
    plan = planner.plan(wf)

    # Pulling run: all steps start pending with inputs=None and queued_at=None
    pulling_run, created = storage.create_run(
        workflow=wf,
        plan=plan,
        initial_status=RunStatus.PULLING,
        request_hash=wf.normalized_hash(),
    )
    assert created is True
    for st in pulling_run.steps:
        assert st.status == StepStatus.PENDING
        assert st.inputs is None
        assert st.queued_at is None

    # Queued run: root step is ready with queued_at set, downstream step is pending with null inputs/queued_at
    queued_run, _ = storage.create_run(
        workflow=wf,
        plan=plan,
        initial_status=RunStatus.QUEUED,
        request_hash=wf.normalized_hash(),
    )
    by_id = {s.step_id: s for s in queued_run.steps}
    assert by_id["gen"].status == StepStatus.READY
    assert by_id["gen"].queued_at is not None
    assert by_id["gen"].inputs == {}
    assert by_id["sr"].status == StepStatus.PENDING
    assert by_id["sr"].inputs is None
    assert by_id["sr"].queued_at is None


def test_sha256_dedup_and_atomic_multi_output_publish(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
    tmp_path: Path,
) -> None:
    _cfg, storage, registry = ready_env

    # Content-addressed deduplication: identical files produce one physical file
    p1 = make_test_png(tmp_path / "img1.png", 32, 32, (10, 20, 30))
    p2 = tmp_path / "img2.png"
    p2.write_bytes(p1.read_bytes())

    a1 = storage.store_uploaded_artifact(
        src_path=p1,
        kind=ArtifactKind.IMAGE,
        metadata={"width": 32, "height": 32, "channels": 3, "color_space": "RGB"},
    )
    a2 = storage.store_uploaded_artifact(
        src_path=p2,
        kind=ArtifactKind.IMAGE,
        metadata={"width": 32, "height": 32, "channels": 3, "color_space": "RGB"},
    )
    assert a1.artifact_id != a2.artifact_id
    assert a1.sha256 == a2.sha256
    assert a1.file_path == a2.file_path
    assert storage.resolve_artifact_path(a1).is_file()

    # Atomic multi-output publish updates artifacts + run_steps + step_cache + execution_records together
    planner = Planner(registry, storage=storage)
    wf = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "multi", "seed": 9},
            )
        ]
    )
    plan = planner.plan(wf)
    run, _ = storage.create_run(
        workflow=wf, plan=plan, initial_status=RunStatus.QUEUED, request_hash=wf.normalized_hash()
    )

    out_a = make_test_png(tmp_path / "out_a.png", 64, 64, (1, 2, 3))
    out_b = make_test_png(tmp_path / "out_b.png", 64, 64, (4, 5, 6))
    step = plan.steps[0]
    cache_key = compute_step_cache_key(
        input_artifacts={},
        model_id=step.model_id,
        implementation_id=step.implementation_id,
        package_version=step.package_version,
        weight_revision=step.weight_revision,
        env_lock_hash=step.env_lock_hash,
        config_or_template_hash=step.config_or_template_hash,
        effective_params=step.effective_params,
        device_name="Mock GPU",
    )

    published = storage.publish_step_outputs(
        run_id=run.run_id,
        step_id="gen",
        pending_outputs=[
            PendingOutputArtifact(
                port="image",
                local_path=out_a,
                kind=ArtifactKind.IMAGE,
                artifact_type="image",
                metadata={"width": 64, "height": 64, "channels": 3, "color_space": "RGB"},
            ),
            PendingOutputArtifact(
                port="preview",
                local_path=out_b,
                kind=ArtifactKind.IMAGE,
                artifact_type="image",
                metadata={"width": 64, "height": 64, "channels": 3, "color_space": "RGB"},
            ),
        ],
        cache_entry=StepCacheRecord(
            cache_key=cache_key,
            model_id=step.model_id,
            implementation_id=step.implementation_id,
            package_version=step.package_version,
            weight_revision=step.weight_revision,
            env_lock_hash=step.env_lock_hash,
            outputs={},
        ),
        execution_record=ExecutionRecord(
            run_id=run.run_id,
            step_id="gen",
            device_name="Mock GPU",
            backend_id=step.backend_id,
            model_id=step.model_id,
            package_version=step.package_version,
            implementation_id=step.implementation_id,
            weight_revision=step.weight_revision,
            env_lock_hash=step.env_lock_hash,
            instance_fingerprint=step.instance_fingerprint,
            effective_params=step.effective_params,
            status="succeeded",
        ),
    )

    assert set(published.keys()) == {"image", "preview"}
    step_rec = storage.get_step(run.run_id, "gen")
    assert step_rec.status == StepStatus.SUCCEEDED
    assert step_rec.outputs == {
        "image": published["image"].artifact_id,
        "preview": published["preview"].artifact_id,
    }
    cached = storage.get_step_cache(cache_key)
    assert cached is not None
    assert cached.outputs == step_rec.outputs
    records = storage.list_execution_records(run_id=run.run_id)
    assert len(records) == 1
    assert records[0].output_hashes == {
        "image": published["image"].sha256,
        "preview": published["preview"].sha256,
    }


def test_gc_root_scanning_protects_non_terminal_runs_workflow_json_and_pinned(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
    tmp_path: Path,
) -> None:
    cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage)

    def _upload(name: str, color: tuple[int, int, int], pinned: bool = False) -> str:
        p = make_test_png(tmp_path / f"{name}.png", 32, 32, color)
        rec = storage.store_uploaded_artifact(
            src_path=p,
            kind=ArtifactKind.IMAGE,
            metadata={"width": 32, "height": 32, "channels": 3, "color_space": "RGB"},
            pinned=pinned,
        )
        return rec.artifact_id

    art_pinned = _upload("pinned", (1, 1, 1), pinned=True)
    art_pulling = _upload("pulling", (2, 2, 2))
    art_cancelling = _upload("cancelling", (3, 3, 3))
    art_unknown = _upload("unknown", (4, 4, 4))
    art_unreferenced = _upload("orphan_candidate", (5, 5, 5))

    # Create non-terminal runs referencing art_pulling (via workflow_json only, inputs_json is NULL!),
    # art_cancelling, and art_unknown
    for status, aid in (
        (RunStatus.PULLING, art_pulling),
        (RunStatus.CANCELLING, art_cancelling),
        (RunStatus.UNKNOWN, art_unknown),
    ):
        wf = Workflow(
            auto_pull=True,
            steps=[
                StepSpec(
                    step_id="sr",
                    kind=StepKind.MODEL,
                    model="realesrgan-x2plus",
                    operation="upscale",
                    inputs={"image": aid},
                )
            ],
        )
        plan = planner.plan(wf)
        storage.create_run(
            workflow=wf,
            plan=plan,
            initial_status=status,
            request_hash=wf.normalized_hash(),
        )

    # Plant an orphan physical file and a stale temp dir + active temp dir
    orphan_phys = cfg.artifacts_dir / "zz" / "deadbeef.png"
    orphan_phys.parent.mkdir(parents=True, exist_ok=True)
    orphan_phys.write_bytes(b"orphan")

    stale_tmp = cfg.temp_dir / "stale_step"
    stale_tmp.mkdir(parents=True, exist_ok=True)
    (stale_tmp / "part.bin").write_bytes(b"stale")

    active_tmp = cfg.temp_dir / "active_step"
    active_tmp.mkdir(parents=True, exist_ok=True)
    (active_tmp / "in_progress.bin").write_bytes(b"busy")

    # Backdate created_at so max_age_days=1 considers everything expired unless protected
    with storage.db.transaction() as conn:
        conn.execute("UPDATE artifacts SET created_at = '2020-01-01T00:00:00.000Z'")

    protected = storage.collect_protected_artifact_ids()
    assert {art_pinned, art_pulling, art_cancelling, art_unknown}.issubset(protected)
    assert art_unreferenced not in protected

    # Dry run must not delete anything
    dry = storage.run_gc(max_age_days=1, dry_run=True, active_temp_dirs={active_tmp})
    assert dry["deleted_artifacts"] == 1
    assert storage.get_artifact(art_unreferenced) is not None
    assert orphan_phys.exists()

    # Real GC removes only unprotected expired artifact, orphan file, and stale temp dir
    res = storage.run_gc(max_age_days=1, dry_run=False, active_temp_dirs={active_tmp})
    assert res["deleted_artifacts"] == 1
    assert res["deleted_orphan_files"] == 1
    assert res["deleted_temp_entries"] == 1

    assert storage.get_artifact(art_unreferenced) is None
    assert storage.get_artifact(art_pinned) is not None
    assert storage.get_artifact(art_pulling) is not None
    assert storage.get_artifact(art_cancelling) is not None
    assert storage.get_artifact(art_unknown) is not None
    assert not orphan_phys.exists()
    assert not stale_tmp.exists()
    assert active_tmp.exists()


def test_p0_8_corrupt_dedup_file_self_heals_on_identical_recompute_and_p1_11_gc_preserves_workers_dir(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
    tmp_path: Path,
) -> None:
    cfg, storage, _registry = ready_env

    # P0-8: Corrupt existing content-addressed file with same length, then re-store identical bytes -> must self-heal!
    p_good = make_test_png(tmp_path / "good.png", 32, 32, (99, 88, 77))
    orig_bytes = p_good.read_bytes()
    art1 = storage.store_uploaded_artifact(
        src_path=p_good,
        kind=ArtifactKind.IMAGE,
        metadata={"width": 32, "height": 32, "channels": 3, "color_space": "RGB"},
    )
    phys = storage.resolve_artifact_path(art1)
    phys.chmod(0o666)
    phys.write_bytes(b"Z" * len(orig_bytes))  # same size_bytes, corrupt content!
    ok_corrupt, _, _ = storage.verify_artifact_integrity(art1.artifact_id)
    assert ok_corrupt is False

    # Re-storing identical bytes MUST detect sha256 mismatch and atomically repair the physical file
    art2 = storage.store_uploaded_artifact(
        src_path=p_good,
        kind=ArtifactKind.IMAGE,
        metadata={"width": 32, "height": 32, "channels": 3, "color_space": "RGB"},
    )
    assert art2.file_path == art1.file_path
    assert phys.read_bytes() == orig_bytes
    ok_healed, _, _ = storage.verify_artifact_integrity(art2.artifact_id)
    assert ok_healed is True

    # P1-11: GC cleans temp_dir/steps and temp_dir/uploads, NEVER touches temp_dir/workers
    workers_dir = cfg.temp_dir / "workers"
    workers_dir.mkdir(parents=True, exist_ok=True)
    worker_log = workers_dir / "wrk_live.log"
    worker_log.write_text("worker running", encoding="utf-8")

    steps_stale = cfg.temp_dir / "steps" / "step_old"
    steps_stale.mkdir(parents=True, exist_ok=True)
    (steps_stale / "out.png").write_bytes(b"old")

    uploads_stale = cfg.temp_dir / "uploads" / "upload_old"
    uploads_stale.mkdir(parents=True, exist_ok=True)
    (uploads_stale / "in.png").write_bytes(b"old")

    storage.run_gc(max_age_days=7, dry_run=False)
    assert worker_log.is_file()
    assert not steps_stale.exists()
    assert not uploads_stale.exists()

