"""Tests for CapabilityRegistry and declarative Model/Task/Env/Backend packages."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from cast_runtime.config import RuntimeConfig
from cast_runtime.models import ReadinessStatus, StepKind, StepSpec, Workflow, sha256_bytes
from cast_runtime.planner.planner import Planner
from cast_runtime.registry.puller import ResourcePuller
from cast_runtime.registry.registry import CapabilityRegistry
from tests.conftest import mark_all_resources_ready


def test_load_real_repo_manifests_and_three_state_transition(isolated_config: RuntimeConfig) -> None:
    registry = CapabilityRegistry(isolated_config)

    # All 7 base kinds + named subtypes loaded from registry/artifacts/
    for kind in ("image", "video", "audio", "mask", "tensor", "text", "json"):
        assert registry.get_artifact_type(kind) is not None
    assert registry.get_artifact_type("lab-frame-embedding@1") is not None
    assert registry.get_artifact_type("vqa-score@1") is not None

    # Tasks loaded as directories (declarative recipes + built-in comfyui-workflow passthrough)
    t2i = registry.get_task("text-to-image@1")
    sr = registry.get_task("image-super-resolution@1")
    comfy_wf = registry.get_task("comfyui-workflow@1")
    assert t2i is not None and t2i.mode == "declarative"
    assert set(t2i.recipes.keys()) == {"z-image-turbo", "sdxl-turbo"}
    # Public task optional params have no hardcoded model defaults (all allow_auto)
    assert t2i.params["width"]["allow_auto"] is True and "default" not in t2i.params["width"]
    assert t2i.params["height"]["allow_auto"] is True and "default" not in t2i.params["height"]
    assert sr is not None and "realesrgan-x2plus" in sr.recipes
    assert comfy_wf is not None and comfy_wf.mode == "comfyui_passthrough"

    # Backends: diffusers & comfyui available before pull; lightx2v has no env profile so invalid locally
    assert registry.get_backend("diffusers") is not None
    assert registry.get_backend("comfyui") is not None
    assert registry.get_backend("diffusers").readiness == ReadinessStatus.AVAILABLE
    assert registry.get_backend("comfyui").readiness == ReadinessStatus.AVAILABLE

    # Models start as AVAILABLE (fresh empty data_dir)
    sdxl = registry.get_model("sdxl-turbo")
    zimage = registry.get_model("z-image-turbo")
    esrgan = registry.get_model("realesrgan-x2plus")
    assert sdxl is not None and sdxl.readiness == ReadinessStatus.AVAILABLE
    assert zimage is not None and zimage.readiness == ReadinessStatus.AVAILABLE
    assert esrgan is not None and esrgan.readiness == ReadinessStatus.AVAILABLE

    # z-image-turbo declares all 4 official variants across 2 engine units
    assert set(zimage.weights.keys()) == {
        "diffusers_bf16",
        "comfyui_bf16",
        "comfyui_int8",
        "comfyui_nvfp4",
    }
    assert {u.unit_id for u in zimage.units} == {
        "z-image-turbo@diffusers-generate",
        "z-image-turbo@comfyui-generate",
    }
    assert {i.id for i in zimage.implementations} == {
        "z-image-turbo@diffusers-generate:diffusers_bf16",
        "z-image-turbo@comfyui-generate:comfyui_bf16",
        "z-image-turbo@comfyui-generate:comfyui_int8",
        "z-image-turbo@comfyui-generate:comfyui_nvfp4",
    }

    # weight_role_mapping auto-populates ComfyUI node_overrides and required_models without hardcoding filenames
    z_int8 = registry.get_implementation("z-image-turbo", "z-image-turbo@comfyui-generate:comfyui_int8")
    assert z_int8 is not None
    assert z_int8.template["node_overrides"]["1"]["unet_name"] == "z_image_turbo_int8_convrot.safetensors"
    assert z_int8.template["node_overrides"]["2"]["clip_name"] == "qwen_3_4b_fp8_mixed.safetensors"
    assert z_int8.template["node_overrides"]["3"]["vae_name"] == "ae.safetensors"
    assert "z_image_turbo_int8_convrot.safetensors" in z_int8.template["required_models"]["diffusion_models"]

    # ready_only filters out AVAILABLE entries
    assert registry.list_models(ready_only=True) == []
    assert registry.list_tasks(ready_only=True) == []

    # After creating env markers & weight files, all valid entries transition to READY
    mark_all_resources_ready(isolated_config, registry)
    assert registry.get_model("sdxl-turbo").readiness == ReadinessStatus.READY
    assert registry.get_model("z-image-turbo").readiness == ReadinessStatus.READY
    assert registry.get_model("realesrgan-x2plus").readiness == ReadinessStatus.READY
    assert registry.get_task("text-to-image@1").readiness == ReadinessStatus.READY
    assert registry.get_task("text-to-image-upscale@1").readiness == ReadinessStatus.READY
    assert registry.get_task("image-super-resolution@1").readiness == ReadinessStatus.READY
    assert registry.get_task("comfyui-workflow@1").readiness == ReadinessStatus.READY
    assert len(registry.list_models(ready_only=True)) == 3
    assert len(registry.list_tasks(ready_only=True)) == 4


def test_env_profile_inheritance_when_omitted(isolated_config: RuntimeConfig) -> None:
    registry = CapabilityRegistry(isolated_config)
    esrgan = registry.get_model("realesrgan-x2plus")
    assert esrgan is not None
    impl = esrgan.implementations[0]
    # realesrgan-x2plus omits env_profile and must inherit comfyui.default_env_profile ("comfyui-base")
    assert impl.env_profile is None
    assert impl.resolved_env_profile == "comfyui-base"
    assert impl.env_lock_hash == registry.get_env_profile("comfyui-base").env_lock_hash


def test_invalid_manifests_rejected_and_excluded_from_snapshot(copied_repo_config: RuntimeConfig) -> None:
    repo = copied_repo_config.repo_root

    # 1. Reserved prefix `workflow:` in model_id must be marked INVALID
    bad_prefix_dir = repo / "registry" / "models" / "bad-prefix"
    bad_prefix_dir.mkdir(parents=True)
    (bad_prefix_dir / "weights.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_id": "workflow:sneaky",
                "package_version": "1.0.0",
                "variants": {},
            }
        ),
        encoding="utf-8",
    )
    (bad_prefix_dir / "diffusers-run.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_id": "workflow:sneaky",
                "unit_id": "diffusers-run",
                "operation": "run",
                "backend": "diffusers",
                "backend_version": ">=0.33.0",
                "inputs": {},
                "outputs": {"image": {"artifact_type": "image"}},
                "params": {},
                "options": {},
            }
        ),
        encoding="utf-8",
    )

    # 2. Unit referencing undeclared weight_variant must be marked INVALID
    bad_wv_dir = repo / "registry" / "models" / "bad-wv-model"
    bad_wv_dir.mkdir(parents=True)
    (bad_wv_dir / "weights.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_id": "bad-wv-model",
                "package_version": "1.0.0",
                "variants": {},
            }
        ),
        encoding="utf-8",
    )
    (bad_wv_dir / "diffusers-run.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_id": "bad-wv-model",
                "unit_id": "diffusers-run",
                "operation": "run",
                "backend": "diffusers",
                "backend_version": ">=0.33.0",
                "inputs": {},
                "outputs": {"image": {"artifact_type": "image"}},
                "weight_variants": {"ghost_variant": {}},
            }
        ),
        encoding="utf-8",
    )

    # 3. Floating weight revision ("main") must be marked INVALID
    bad_rev_dir = repo / "registry" / "models" / "bad-rev-model"
    bad_rev_dir.mkdir(parents=True)
    (bad_rev_dir / "weights.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_id": "bad-rev-model",
                "package_version": "1.0.0",
                "variants": {
                    "v1": {
                        "source": {"type": "huggingface", "repo_id": "org/repo"},
                        "revision": "main",
                        "files": [{"remote_path": "a.bin", "target_path": "a.bin"}],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (bad_rev_dir / "diffusers-gen.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_id": "bad-rev-model",
                "unit_id": "diffusers-gen",
                "operation": "gen",
                "backend": "diffusers",
                "backend_version": ">=0.33.0",
                "inputs": {},
                "outputs": {"image": {"artifact_type": "image"}},
                "weight_variants": {"v1": {}},
            }
        ),
        encoding="utf-8",
    )

    registry = CapabilityRegistry(copied_repo_config)

    assert registry.get_model("workflow:sneaky").readiness == ReadinessStatus.INVALID
    assert "workflow:" in (registry.get_model("workflow:sneaky").invalid_reason or "")
    assert registry.get_model("bad-wv-model").readiness == ReadinessStatus.INVALID
    assert registry.get_model("bad-rev-model").readiness == ReadinessStatus.INVALID

    # Invalid entries MUST NOT appear in valid implementations or read-only planning snapshot
    valid_models = {i.model_id for i in registry.list_valid_implementations()}
    assert "workflow:sneaky" not in valid_models
    assert "bad-wv-model" not in valid_models
    assert "bad-rev-model" not in valid_models

    summary = registry.build_summary()
    snap_models = {i["model_id"] for i in summary["implementations"]}
    assert "workflow:sneaky" not in snap_models
    assert "bad-wv-model" not in snap_models
    assert "bad-rev-model" not in snap_models


def test_config_or_template_hash_changes_when_mappings_or_template_change(
    copied_repo_config: RuntimeConfig,
) -> None:
    repo = copied_repo_config.repo_root
    registry = CapabilityRegistry(copied_repo_config)

    impl_id = "sdxl-turbo@comfyui-generate:fp16_single_file"
    orig_impl = registry.get_implementation("sdxl-turbo", impl_id)
    assert orig_impl is not None
    h_0 = orig_impl.config_or_template_hash

    # 1. Modify param_node_mapping in comfyui-generate.yaml without changing .api.json
    unit_path = repo / "registry" / "models" / "sdxl-turbo" / "comfyui-generate.yaml"
    udata = yaml.safe_load(unit_path.read_text(encoding="utf-8"))
    udata["template"]["param_node_mapping"]["prompt"]["field"] = "text_modified"
    unit_path.write_text(yaml.safe_dump(udata, sort_keys=False), encoding="utf-8")

    registry.reload()
    h_1 = registry.get_implementation("sdxl-turbo", impl_id).config_or_template_hash
    assert h_1 != h_0

    # 2. Modify sibling comfyui-generate.api.json content -> hash changes again
    tpl_path = repo / "registry" / "models" / "sdxl-turbo" / "comfyui-generate.api.json"
    tpl_json = json.loads(tpl_path.read_text(encoding="utf-8"))
    tpl_json["_test_marker"] = {"class_type": "Note", "inputs": {"text": "v2"}}
    tpl_path.write_text(json.dumps(tpl_json), encoding="utf-8")

    registry.reload()
    h_2 = registry.get_implementation("sdxl-turbo", impl_id).config_or_template_hash
    assert h_2 != h_1


def test_verify_frozen_step_resources_detects_missing_or_tampered_assets(
    copied_repo_config: RuntimeConfig,
) -> None:
    # Rewrite sdxl-turbo weights to tiny exact stub sizes + sha256 in our isolated temp repo copy
    wpath = copied_repo_config.repo_root / "registry" / "models" / "sdxl-turbo" / "weights.yaml"
    wdata = yaml.safe_load(wpath.read_text(encoding="utf-8"))
    for wv in wdata["variants"].values():
        for wf_entry in wv["files"]:
            stub_bytes = f"stub-weight:{wf_entry['target_path']}".encode("utf-8")
            wf_entry["size_bytes"] = len(stub_bytes)
            wf_entry["sha256"] = sha256_bytes(stub_bytes)
    wpath.write_text(yaml.safe_dump(wdata, sort_keys=False), encoding="utf-8")

    registry = CapabilityRegistry(copied_repo_config)
    mark_all_resources_ready(copied_repo_config, registry)

    planner = Planner(registry)
    wf = Workflow(
        steps=[
            StepSpec(
                step_id="t1",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="comfyui",
                params={"prompt": "a cat", "seed": 42},
            )
        ]
    )
    plan = planner.plan(wf)
    step = plan.steps[0]

    ok, reasons = registry.verify_frozen_step_resources(step)
    assert ok and reasons == []

    # Mutate weight file size -> frozen verification must catch size_bytes mismatch
    first_wf = Path(step.bound_resources["weight_files"][0]["local_path"])
    orig_weight_bytes = first_wf.read_bytes()
    first_wf.write_bytes(orig_weight_bytes + b"extra")
    ok_sz, reasons_sz = registry.verify_frozen_step_resources(step)
    assert not ok_sz
    assert any("size" in r.lower() for r in reasons_sz)
    first_wf.write_bytes(orig_weight_bytes)

    # Mutate template file on disk -> frozen verification must catch digest change
    tpl_path = Path(step.bound_resources["template_path"])
    tpl_path.write_text("{}", encoding="utf-8")
    ok2, reasons2 = registry.verify_frozen_step_resources(step)
    assert not ok2
    assert any("changed" in r for r in reasons2)


def test_real_uv_locks_sdxl_digests_missing_lock_invalid_and_verify_only_and_refresh(
    copied_repo_config: RuntimeConfig,
) -> None:
    """P0-1, P0-2, P1-1, P1-2, P1-4, P1-13 regressions + variant-scoped pull resolution."""
    from cast_runtime.errors import CastError, ErrorCode

    repo = copied_repo_config.repo_root

    # P0-1 & P0-2: Real uv.lock files exist and pin critical upstream packages
    diff_pyproject = (repo / "registry" / "envs" / "diffusers-base" / "pyproject.toml").read_text(encoding="utf-8")
    comfy_pyproject = (repo / "registry" / "envs" / "comfyui-base" / "pyproject.toml").read_text(encoding="utf-8")
    assert "diffusers==0.43.0" in diff_pyproject
    assert "comfyui-frontend-package==1.61.13" in comfy_pyproject
    assert "comfy-kitchen==0.2.43" in comfy_pyproject
    assert "comfy-aimdo==0.6.2" in comfy_pyproject
    assert (repo / "registry" / "envs" / "diffusers-base" / "uv.lock").is_file()
    assert (repo / "registry" / "envs" / "comfyui-base" / "uv.lock").is_file()

    # P1-1: Accurate SDXL-Turbo size_bytes & sha256 declared in weights.yaml
    expected_size = 6938081905
    expected_sha = "e869ac7d6942cb327d68d5ed83a40447aadf20e0c3358d98b2cc9e270db0da26"
    sdxl_raw = yaml.safe_load((repo / "registry" / "models" / "sdxl-turbo" / "weights.yaml").read_text(encoding="utf-8"))
    ckpt_entry = sdxl_raw["variants"]["fp16_single_file"]["files"][0]
    assert ckpt_entry["size_bytes"] == expected_size
    assert ckpt_entry["sha256"] == expected_sha

    # Variant-scoped pull resolution only returns the requested variant's weights
    reg0 = CapabilityRegistry(copied_repo_config)
    int8_targets = reg0.resolve_pull_targets("z-image-turbo", backend="comfyui", variant="comfyui_int8")
    int8_paths = {r.target_path for r in int8_targets if r.resource_type == "weight_file"}
    assert "diffusion_models/z_image_turbo_int8_convrot.safetensors" in int8_paths
    assert "diffusion_models/z_image_turbo_bf16.safetensors" not in int8_paths
    assert "diffusion_models/z_image_turbo_nvfp4.safetensors" not in int8_paths

    # P1-2 & P1-4 & P1-13: Small custom model testing verify_only corrupt detection, refresh_readiness, and cancel_check
    small_bytes = b"tiny-model-weights-v1"
    small_sha = sha256_bytes(small_bytes)
    tiny_dir = repo / "registry" / "models" / "tiny-check"
    tiny_dir.mkdir(parents=True)
    (tiny_dir / "weights.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_id": "tiny-check",
                "package_version": "1.0.0",
                "variants": {
                    "w1": {
                        "source": {"type": "direct_url", "url": "https://example.invalid/tiny.bin"},
                        "revision": "v1.0.0",
                        "files": [
                            {
                                "role": "checkpoint",
                                "remote_path": "tiny.bin",
                                "target_path": "tiny/tiny.bin",
                                "size_bytes": len(small_bytes),
                                "sha256": small_sha,
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tiny_dir / "diffusers-run.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_id": "tiny-check",
                "unit_id": "diffusers-run",
                "operation": "run",
                "backend": "diffusers",
                "backend_version": ">=0.33.0,<1.0.0",
                "inputs": {},
                "outputs": {"image": {"artifact_type": "image"}},
                "weight_variants": {"w1": {}},
                "params": {},
                "options": {},
            }
        ),
        encoding="utf-8",
    )

    registry = CapabilityRegistry(copied_repo_config)
    assert registry.get_model("tiny-check").readiness == ReadinessStatus.AVAILABLE

    # Prepare env marker & valid tiny weight on disk, then call lightweight refresh_readiness() (no reload!)
    env = registry.get_env_profile("diffusers-base")
    env_root = copied_repo_config.envs_dir / "diffusers-base"
    env_root.mkdir(parents=True, exist_ok=True)
    (env_root / ".ready.json").write_text(
        json.dumps(
            {
                "env_profile_id": "diffusers-base",
                "env_lock_hash": env.env_lock_hash,
                "python_executable": sys.executable,
            }
        ),
        encoding="utf-8",
    )
    weight_file = copied_repo_config.weights_dir / "tiny" / "tiny.bin"
    weight_file.parent.mkdir(parents=True, exist_ok=True)
    weight_file.write_bytes(small_bytes)

    registry.refresh_readiness()
    assert registry.get_model("tiny-check").readiness == ReadinessStatus.READY

    puller = ResourcePuller(copied_repo_config, registry)
    ok_res = puller.pull_target("tiny-check", verify_only=True)
    assert ok_res["verify_only"] is True

    # P1-13: cancel_check immediately aborts pull with CANCELLED
    try:
        puller.pull_target("tiny-check", verify_only=True, cancel_check=lambda: True)
        raise AssertionError("Expected CANCELLED when cancel_check returns True")
    except CastError as exc:
        assert exc.code == ErrorCode.CANCELLED

    # P1-2: Corrupt the existing weight file (same length, wrong bytes) -> verify_only MUST detect sha256 mismatch
    weight_file.write_bytes(b"X" * len(small_bytes))
    try:
        puller.pull_target("tiny-check", verify_only=True)
        raise AssertionError("Expected verify_only to detect corrupt existing weight")
    except CastError as exc:
        assert exc.code == ErrorCode.MISSING_RESOURCE
        assert "sha256" in exc.message.lower()

    # P0-1: Deleting uv.lock from an env template MUST mark that env_profile INVALID
    (repo / "registry" / "envs" / "diffusers-base" / "uv.lock").unlink()
    registry.reload()
    assert registry.get_env_profile("diffusers-base").readiness == ReadinessStatus.INVALID
