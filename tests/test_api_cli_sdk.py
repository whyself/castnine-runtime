"""End-to-end API (FastAPI TestClient), Python SDK (CastClient), and CLI (Typer) tests."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from cast_runtime.api.app import create_app
from cast_runtime.cli import main as cli_main
from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import ArtifactKind, RunStatus, StepKind, StepSpec, StepStatus, Workflow
from cast_runtime.sdk.client import CastClient
from tests.conftest import make_test_npy, make_test_png
from tests.test_executor import _build_mock_engine, _wait_for_run


@pytest.fixture
def api_env(isolated_config: RuntimeConfig):
    engine, diff_adapter, comfy_adapter, pm, probe = _build_mock_engine(isolated_config)
    app = create_app(isolated_config, engine=engine, manage_engine_lifecycle=False)
    with TestClient(app) as http_client:
        yield {
            "config": isolated_config,
            "engine": engine,
            "diff_adapter": diff_adapter,
            "comfy_adapter": comfy_adapter,
            "pm": pm,
            "probe": probe,
            "http": http_client,
            "sdk": CastClient(base_url="http://testserver/v1", http_client=http_client),
        }
    engine.stop()


# ---------------------------------------------------------------------------
# 1. All 19 HTTP REST API Routes, Idempotency, Sync vs Async Errors, SSE
# ---------------------------------------------------------------------------


def test_discovery_health_and_artifact_routes(api_env: dict[str, Any], tmp_path: Path) -> None:
    http: TestClient = api_env["http"]

    # Health & capability discovery
    r_health = http.get("/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["device_frozen"] is False

    assert http.get("/v1/models").status_code == 200
    ready_models = http.get("/v1/models?ready_only=true").json()["models"]
    assert len(ready_models) == 3
    assert {m["model_id"] for m in ready_models} == {"sdxl-turbo", "z-image-turbo", "realesrgan-x2plus"}
    assert http.get("/v1/models/sdxl-turbo").status_code == 200
    assert http.get("/v1/models/z-image-turbo").status_code == 200
    assert http.get("/v1/models/no-such-model").status_code == 404
    assert http.get("/v1/models/no-such-model").json()["code"] == "NOT_FOUND"

    tasks = http.get("/v1/tasks").json()["tasks"]
    assert {t["task_id"] for t in tasks} >= {
        "text-to-image@1",
        "image-super-resolution@1",
        "comfyui-workflow@1",
    }
    ready_tasks = http.get("/v1/tasks?ready_only=true").json()["tasks"]
    assert len(ready_tasks) == 4
    r_t2i = http.get("/v1/tasks/text-to-image@1")
    assert r_t2i.status_code == 200
    assert {r["recipe_id"] for r in r_t2i.json()["recipes"]} == {"z-image-turbo", "sdxl-turbo"}
    assert http.get("/v1/tasks/comfyui-workflow@1").status_code == 200
    assert http.get("/v1/tasks/ghost@1").status_code == 404
    assert http.get("/v1/workflows").status_code == 404

    backends = http.get("/v1/backends").json()["backends"]
    assert {b["backend_id"] for b in backends} >= {"diffusers", "comfyui", "lightx2v"}

    # Upload valid PNG artifact -> 201 + GET metadata + GET content
    png_path = make_test_png(tmp_path / "in.png", 64, 48)
    with png_path.open("rb") as fh:
        r_up = http.post(
            "/v1/artifacts",
            data={"kind": "image"},
            files={"file": ("in.png", fh, "image/png")},
        )
    assert r_up.status_code == 201
    art = r_up.json()
    aid = art["artifact_id"]
    assert art["metadata"]["width"] == 64 and art["metadata"]["height"] == 48

    assert http.get(f"/v1/artifacts/{aid}").status_code == 200
    r_dl = http.get(f"/v1/artifacts/{aid}/content")
    assert r_dl.status_code == 200
    assert r_dl.content == png_path.read_bytes()

    # Upload tensor missing semantic metadata -> 400 INVALID_INPUT
    npy_path = make_test_npy(tmp_path / "raw.npy", shape=(2, 1024))
    with npy_path.open("rb") as fh:
        r_bad_tensor = http.post(
            "/v1/artifacts",
            data={"kind": "tensor"},
            files={"file": ("raw.npy", fh, "application/octet-stream")},
        )
    assert r_bad_tensor.status_code == 400
    assert r_bad_tensor.json()["code"] == "INVALID_INPUT"


def test_idempotency_202_200_409_and_sync_vs_async_errors_and_sse(api_env: dict[str, Any]) -> None:
    http: TestClient = api_env["http"]
    engine = api_env["engine"]
    diff_adapter = api_env["diff_adapter"]

    wf_body = {
        "workflow_id": "wf_idem_test",
        "steps": [
            {
                "step_id": "gen",
                "kind": "model",
                "model": "sdxl-turbo",
                "operation": "generate",
                "backend": "diffusers",
                "params": {"prompt": "idem", "width": 256, "height": 256, "seed": 42},
            }
        ],
    }

    # POST /plans dry-run & sync 422 BUDGET_EXCEEDED
    r_plan = http.post("/v1/plans", json={"workflow": wf_body})
    assert r_plan.status_code == 200
    assert r_plan.json()["steps"][0]["seed"] == 42

    bad_budget_wf = {**wf_body, "budget": {"max_vram_mib": 1000}}
    r_budget = http.post("/v1/plans", json={"workflow": bad_budget_wf})
    assert r_budget.status_code == 422
    assert r_budget.json()["code"] == "BUDGET_EXCEEDED"

    # Idempotency-Key: first -> 202, same key+body -> 200 same run_id, same key+diff body -> 409
    r1 = http.post("/v1/runs", json=wf_body, headers={"Idempotency-Key": "key-alpha"})
    assert r1.status_code == 202
    run_id = r1.json()["run_id"]

    r2 = http.post("/v1/runs", json=wf_body, headers={"Idempotency-Key": "key-alpha"})
    assert r2.status_code == 200
    assert r2.json()["run_id"] == run_id

    diff_body = {**wf_body, "workflow_id": "wf_different"}
    r3 = http.post("/v1/runs", json=diff_body, headers={"Idempotency-Key": "key-alpha"})
    assert r3.status_code == 409
    assert r3.json()["code"] == "IDEMPOTENCY_CONFLICT"

    # Wait for run 1 to succeed and verify SSE event stream emits run_status + done
    done = _wait_for_run(engine, run_id)
    assert done.status == RunStatus.SUCCEEDED
    sse_events: list[str] = []
    with http.stream("GET", f"/v1/runs/{run_id}/events") as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        for line in resp.iter_lines():
            if line.startswith("event:"):
                sse_events.append(line.split(":", 1)[1].strip())
    assert "run_status" in sse_events
    assert "done" in sse_events

    # Cancelling an already-succeeded run -> 409 INVALID_STATE
    r_cancel_done = http.post(f"/v1/runs/{run_id}/cancel")
    assert r_cancel_done.status_code == 409
    assert r_cancel_done.json()["code"] == "INVALID_STATE"

    # Async failure separation: POST /runs returns 202, GET /runs/{id} ALWAYS returns 200 with structured error
    diff_adapter.fail_steps.add("fail_step")
    wf_fail = {
        "steps": [
            {
                "step_id": "fail_step",
                "kind": "model",
                "model": "sdxl-turbo",
                "operation": "generate",
                "backend": "diffusers",
                "params": {"prompt": "oom", "width": 256, "height": 256, "seed": 99},
            }
        ]
    }
    r_sub_fail = http.post("/v1/runs", json=wf_fail)
    assert r_sub_fail.status_code == 202
    fail_run_id = r_sub_fail.json()["run_id"]
    _wait_for_run(engine, fail_run_id)

    r_get_fail = http.get(f"/v1/runs/{fail_run_id}")
    assert r_get_fail.status_code == 200  # Always 200 for existing run!
    body_fail = r_get_fail.json()
    assert body_fail["status"] == "failed"
    assert body_fail["error"]["code"] == "OUT_OF_MEMORY"

    # POST /runs/{id}/retry -> 202 with parent_run_id
    diff_adapter.fail_steps.clear()
    r_retry = http.post(f"/v1/runs/{fail_run_id}/retry", json={"step_id": "fail_step"})
    assert r_retry.status_code == 202
    retry_body = r_retry.json()
    assert retry_body["parent_run_id"] == fail_run_id
    assert _wait_for_run(engine, retry_body["run_id"]).status == RunStatus.SUCCEEDED

    # Queue & GC routes
    assert http.get("/v1/queue").status_code == 200
    r_gc = http.post("/v1/gc", json={"max_age_days": 0, "dry_run": True})
    assert r_gc.status_code == 200
    assert r_gc.json()["dry_run"] is True


def test_cancel_and_reconcile_http_status_codes(api_env: dict[str, Any]) -> None:
    http: TestClient = api_env["http"]
    engine = api_env["engine"]
    diff_adapter = api_env["diff_adapter"]

    # Active cancel -> 202, repeat cancel after cancelled -> 200
    diff_adapter.started_event = threading.Event()
    diff_adapter.block_event = threading.Event()
    r_sub = http.post(
        "/v1/runs",
        json={
            "steps": [
                {
                    "step_id": "slow",
                    "kind": "model",
                    "model": "sdxl-turbo",
                    "operation": "generate",
                    "backend": "diffusers",
                    "params": {"prompt": "slow", "width": 256, "height": 256, "seed": 5},
                }
            ]
        },
    )
    assert r_sub.status_code == 202
    rid = r_sub.json()["run_id"]
    assert diff_adapter.started_event.wait(timeout=3.0)

    r_c1 = http.post(f"/v1/runs/{rid}/cancel")
    assert r_c1.status_code == 202
    diff_adapter.block_event.set()
    _wait_for_run(engine, rid)

    r_c2 = http.post(f"/v1/runs/{rid}/cancel")
    assert r_c2.status_code == 200
    assert r_c2.json()["status"] == "cancelled"

    # P1-14 regression: omitting workflow_id with identical payload & Idempotency-Key returns 202 then 200 (not 409)
    no_wf_id_body = {
        "steps": [
            {
                "step_id": "g",
                "kind": "model",
                "model": "sdxl-turbo",
                "operation": "generate",
                "backend": "diffusers",
                "params": {"prompt": "omit-id", "width": 256, "height": 256, "seed": 21},
            }
        ]
    }
    r_om1 = http.post("/v1/runs", json=no_wf_id_body, headers={"Idempotency-Key": "key-no-wf-id"})
    assert r_om1.status_code == 202
    r_om2 = http.post("/v1/runs", json=no_wf_id_body, headers={"Idempotency-Key": "key-no-wf-id"})
    assert r_om2.status_code == 200
    assert r_om2.json()["run_id"] == r_om1.json()["run_id"]
    _wait_for_run(engine, r_om1.json()["run_id"])

    # SDK shortcut idempotency when workflow_id is omitted
    sdk: CastClient = api_env["sdk"]
    s_r1 = sdk.run_model(
        "sdxl-turbo", "generate", params={"prompt": "sdk-idem", "width": 256, "height": 256, "seed": 22},
        backend="diffusers", idempotency_key="sdk-key-1",
    )
    s_r2 = sdk.run_model(
        "sdxl-turbo", "generate", params={"prompt": "sdk-idem", "width": 256, "height": 256, "seed": 22},
        backend="diffusers", idempotency_key="sdk-key-1",
    )
    assert s_r2.run_id == s_r1.run_id
    _wait_for_run(engine, s_r1.run_id)

    # Reconcile on non-unknown run -> 409 INVALID_STATE
    r_bad_rec = http.post(f"/v1/runs/{rid}/reconcile", json={"action": "mark_failed"})
    assert r_bad_rec.status_code == 409
    assert r_bad_rec.json()["code"] == "INVALID_STATE"

    # Mark run unknown -> reconcile(mark_failed) returns 200 and unfreezes device
    engine.mark_run_unknown(rid, "slow", reason="test freeze")
    assert http.get("/v1/health").json()["device_frozen"] is True
    r_rec = http.post(f"/v1/runs/{rid}/reconcile", json={"action": "mark_failed"})
    assert r_rec.status_code == 200
    assert r_rec.json()["reconciled"] is True
    assert r_rec.json()["device_frozen"] is False


# ---------------------------------------------------------------------------
# 2. Python SDK (`CastClient`) & Official Example Workflows
# ---------------------------------------------------------------------------


def test_sdk_unified_entries_and_all_three_example_workflows(
    api_env: dict[str, Any], repo_root: Path, tmp_path: Path
) -> None:
    sdk: CastClient = api_env["sdk"]

    # 1. Multi-step workflows (single Diffusers, cross-backend, ComfyUI passthrough, nested flatten, multi-step task)
    inline_workflows = [
        (
            "single_diffusers",
            {
                "steps": [
                    {
                        "step_id": "gen",
                        "kind": "model",
                        "model": "sdxl-turbo",
                        "operation": "generate",
                        "backend": "diffusers",
                        "params": {"prompt": "red fox", "width": 512, "height": 512, "steps": 2, "seed": 42},
                    }
                ]
            },
        ),
        (
            "cross_backend_upscale",
            {
                "steps": [
                    {
                        "step_id": "gen",
                        "kind": "model",
                        "model": "sdxl-turbo",
                        "operation": "generate",
                        "backend": "diffusers",
                        "params": {"prompt": "owl", "width": 512, "height": 512, "steps": 2, "seed": 108},
                    },
                    {
                        "step_id": "sr",
                        "kind": "task",
                        "task": "image-super-resolution@1",
                        "inputs": {"image": {"from": "gen.image"}},
                        "params": {"scale": 2},
                    },
                ]
            },
        ),
        (
            "comfyui_passthrough",
            {
                "steps": [
                    {
                        "step_id": "comfy_graph",
                        "kind": "task",
                        "task": "comfyui-workflow@1",
                        "params": {
                            "workflow_api_json": {
                                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_turbo_1.0_fp16.safetensors"}},
                                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "kyoto", "clip": ["1", 1]}},
                                "11": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
                            },
                            "output_node_mapping": {"image": {"node_id": "11", "expected_width": 256, "expected_height": 256}},
                        },
                    }
                ]
            },
        ),
        (
            "nested_flatten",
            {
                "steps": [
                    {
                        "step_id": "art_pipeline",
                        "kind": "workflow",
                        "steps": [
                            {"step_id": "gen", "task": "text-to-image@1", "params": {"prompt": "snow leopard", "seed": 42}},
                            {"step_id": "upscale", "task": "image-super-resolution@1", "inputs": {"image": {"from": "gen.image"}}},
                        ],
                        "outputs": {"image": {"from": "upscale.image"}},
                    }
                ]
            },
        ),
        (
            "multi_step_task",
            {
                "steps": [
                    {"step_id": "hd", "task": "text-to-image-upscale@1", "params": {"prompt": "alpine fox", "seed": 42}}
                ]
            },
        ),
    ]
    for name, wf_dict in inline_workflows:
        plan = sdk.plan(wf_dict)
        assert len(plan.steps) >= 1
        run = sdk.run_workflow(wf_dict)
        done = sdk.wait(run.run_id, poll_interval=0.02, timeout=5.0)
        assert done.status == RunStatus.SUCCEEDED, f"{name} failed: {done.error}"

    # 2. run_model, run_task (with local file auto-upload), run_comfyui_workflow, download_artifact
    r_mod = sdk.run_model(
        "sdxl-turbo",
        "generate",
        inputs={},
        params={"prompt": "sdk model", "width": 256, "height": 256, "seed": 3},
        backend="diffusers",
    )
    d_mod = sdk.wait(r_mod.run_id, poll_interval=0.02, timeout=5.0)
    assert d_mod.status == RunStatus.SUCCEEDED

    local_in = make_test_png(tmp_path / "auto_upload.png", 128, 128)
    r_task = sdk.run_task(
        "image-super-resolution@1",
        inputs={"image": local_in},
        params={"scale": 2},
    )
    d_task = sdk.wait(r_task.run_id, poll_interval=0.02, timeout=5.0)
    assert d_task.status == RunStatus.SUCCEEDED
    out_art_id = d_task.steps[0].outputs["image"]
    downloaded = sdk.download_artifact(out_art_id, tmp_path / "downloaded.png")
    assert downloaded.is_file() and downloaded.stat().st_size > 0

    comfy_graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_turbo_1.0_fp16.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "sdk passthrough", "clip": ["1", 1]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "sdk_pass"}},
    }
    r_pass = sdk.run_comfyui_workflow(
        comfy_graph,
        node_overrides={"2": {"text": "overridden prompt"}},
    )
    assert sdk.wait(r_pass.run_id, poll_interval=0.02, timeout=5.0).status == RunStatus.SUCCEEDED

    # 3. run_workflow reuse_cache=None preserves workflow setting, reuse_cache=False overrides
    wf_cached = Workflow(
        steps=[
            StepSpec(
                step_id="g",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "sdk model", "width": 256, "height": 256, "seed": 3},
                reuse_cache=True,
            )
        ]
    )
    r_hit = sdk.wait(sdk.run_workflow(wf_cached, reuse_cache=None).run_id, poll_interval=0.02, timeout=5.0)
    assert r_hit.steps[0].cache_hit is True

    r_miss = sdk.wait(sdk.run_workflow(wf_cached, reuse_cache=False).run_id, poll_interval=0.02, timeout=5.0)
    assert r_miss.steps[0].cache_hit is False

    # Queue snapshot via SDK
    q = sdk.get_queue()
    assert q.device_frozen is False
    assert q.hardware is not None


# ---------------------------------------------------------------------------
# 3. Typer CLI (`cast`) Commands
# ---------------------------------------------------------------------------


def test_cli_offline_and_server_backed_commands(
    api_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    http_client: TestClient = api_env["http"]

    # Patch CLI client factory to talk to our in-process FastAPI TestClient
    monkeypatch.setattr(
        cli_main,
        "_make_client",
        lambda _server: CastClient(base_url="http://testserver/v1", http_client=http_client),
    )

    # Offline doctor --json
    res_doc = runner.invoke(cli_main.app, ["doctor", "--json"])
    assert res_doc.exit_code == 0, res_doc.output
    doc_json = json.loads(res_doc.output)
    assert "backends" in doc_json and "hardware" in doc_json

    # Server-backed discovery commands
    res_models = runner.invoke(cli_main.app, ["models", "--ready-only", "--json"])
    assert res_models.exit_code == 0, res_models.output
    assert len(json.loads(res_models.output)) == 3

    res_tasks = runner.invoke(cli_main.app, ["tasks", "--ready-only", "--json"])
    assert res_tasks.exit_code == 0, res_tasks.output
    assert len(json.loads(res_tasks.output)) == 4

    # cast plan <workflow.yaml> --json
    ex1 = tmp_path / "single_diffusers_sdxl_turbo.yaml"
    ex1.write_text(
        json.dumps(
            {
                "workflow_id": "cli-single-diffusers",
                "steps": [
                    {
                        "step_id": "gen",
                        "kind": "model",
                        "model": "sdxl-turbo",
                        "operation": "generate",
                        "backend": "diffusers",
                        "params": {"prompt": "red fox", "width": 512, "height": 512, "steps": 2, "seed": 42},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    res_plan = runner.invoke(cli_main.app, ["plan", str(ex1), "--json"])
    assert res_plan.exit_code == 0, res_plan.output
    assert "plan_id" in json.loads(res_plan.output)

    # cast run <workflow.yaml> --detach --no-cache --json
    res_run = runner.invoke(cli_main.app, ["run", str(ex1), "--detach", "--no-cache", "--json"])
    assert res_run.exit_code == 0, res_run.output
    run_id = json.loads(res_run.output)["run_id"]
    _wait_for_run(api_env["engine"], run_id)

    # cast status <run_id> --json
    res_status = runner.invoke(cli_main.app, ["status", run_id, "--json"])
    assert res_status.exit_code == 0, res_status.output
    assert json.loads(res_status.output)["status"] == "succeeded"

    # cast run --model sdxl-turbo --op generate --param prompt=hi --param seed=1 --detach --json
    res_run_mod = runner.invoke(
        cli_main.app,
        [
            "run",
            "--model",
            "sdxl-turbo",
            "--op",
            "generate",
            "--backend",
            "diffusers",
            "--param",
            "prompt=hi",
            "--param",
            "seed=1",
            "--detach",
            "--json",
        ],
    )
    assert res_run_mod.exit_code == 0, res_run_mod.output
    _wait_for_run(api_env["engine"], json.loads(res_run_mod.output)["run_id"])

    # cast queue --json & cast gc --dry-run --json
    res_q = runner.invoke(cli_main.app, ["queue", "--json"])
    assert res_q.exit_code == 0, res_q.output
    assert "device_frozen" in json.loads(res_q.output)

    res_gc = runner.invoke(cli_main.app, ["gc", "--max-age", "7d", "--max-size", "50GB", "--dry-run", "--json"])
    assert res_gc.exit_code == 0, res_gc.output
    assert json.loads(res_gc.output)["dry_run"] is True

    # cast cancel, cast retry, cast reconcile via CLI
    diff_adapter = api_env["diff_adapter"]
    diff_adapter.fail_steps.add("main")
    res_fail = runner.invoke(
        cli_main.app,
        [
            "run",
            "--model",
            "sdxl-turbo",
            "--op",
            "generate",
            "--backend",
            "diffusers",
            "--param",
            "prompt=cli_fail",
            "--param",
            "seed=7",
            "--detach",
            "--json",
        ],
    )
    assert res_fail.exit_code == 0, res_fail.output
    fail_rid = json.loads(res_fail.output)["run_id"]
    _wait_for_run(api_env["engine"], fail_rid)

    diff_adapter.fail_steps.clear()
    res_retry = runner.invoke(
        cli_main.app,
        ["retry", fail_rid, "--step", "main", "--override", "seed=8", "--detach", "--json"],
    )
    assert res_retry.exit_code == 0, res_retry.output
    retry_json = json.loads(res_retry.output)
    assert retry_json["parent_run_id"] == fail_rid
    _wait_for_run(api_env["engine"], retry_json["run_id"])

    # Mark failed run unknown and resolve via `cast reconcile --action mark-failed --json`
    api_env["engine"].mark_run_unknown(fail_rid, "main", reason="cli reconcile test")
    res_rec = runner.invoke(
        cli_main.app,
        ["reconcile", fail_rid, "--action", "mark-failed", "--json"],
    )
    assert res_rec.exit_code == 0, res_rec.output
    assert json.loads(res_rec.output)["device_frozen"] is False

    # Active run cancelled via `cast cancel --wait --json`
    diff_adapter.started_event = threading.Event()
    diff_adapter.block_event = threading.Event()
    res_slow = runner.invoke(
        cli_main.app,
        [
            "run",
            "--model",
            "sdxl-turbo",
            "--op",
            "generate",
            "--backend",
            "diffusers",
            "--param",
            "prompt=cli_cancel",
            "--param",
            "seed=9",
            "--detach",
            "--json",
        ],
    )
    assert res_slow.exit_code == 0, res_slow.output
    slow_rid = json.loads(res_slow.output)["run_id"]
    assert diff_adapter.started_event.wait(timeout=3.0)
    threading.Timer(0.1, diff_adapter.block_event.set).start()
    res_cancel = runner.invoke(cli_main.app, ["cancel", slow_rid, "--wait", "--json"])
    assert res_cancel.exit_code == 0, res_cancel.output
    assert json.loads(res_cancel.output)["status"] == "cancelled"

