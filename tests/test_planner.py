"""Tests for Planner, StaticPlanningPolicy, budget gates, and pluggable PlanningPolicy decoupling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import (
    BudgetConstraints,
    QualityConstraints,
    ReadOnlyContextSnapshot,
    StepKind,
    StepSpec,
    Workflow,
)
from cast_runtime.planner.planner import Planner
from cast_runtime.planner.policy import PlanProposal, PlanningPolicy, StepCandidate, StepDecision
from cast_runtime.planner.static_policy import StaticPlanningPolicy
from cast_runtime.registry.registry import CapabilityRegistry
from cast_runtime.storage.store import StorageManager
from tests.conftest import make_test_png, mark_all_resources_ready


def test_auto_resolution_deterministic_lexicographical_tie_break_and_seed_freezing(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    _cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage, policy=StaticPlanningPolicy(seed_generator=lambda: 123456))

    wf = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.TASK,
                task="text-to-image@1",
                model="auto",
                backend="auto",
                params={"prompt": "a golden retriever", "steps": "auto", "seed": "auto"},
            ),
            StepSpec(
                step_id="sr",
                kind=StepKind.TASK,
                task="image-super-resolution@1",
                model="auto",
                backend="auto",
                inputs={"image": {"from": "gen.image"}},
                params={"scale": 2},
            ),
        ]
    )

    plan = planner.plan(wf)
    assert len(plan.steps) == 2

    # Static heuristic picks higher native resolution (1024x1024 z-image-turbo) first when hardware fits
    # and does NOT clamp omitted width/height to 512 (task leaves optional params open).
    gen_step = plan.get_step("gen")
    assert gen_step.model_id == "z-image-turbo"
    assert gen_step.unit_id == "z-image-turbo@comfyui-generate"
    assert gen_step.weight_variant == "comfyui_bf16"
    assert gen_step.implementation_id == "z-image-turbo@comfyui-generate:comfyui_bf16"
    assert gen_step.backend_id == "comfyui"
    assert gen_step.effective_params["width"] == 1024
    assert gen_step.effective_params["height"] == 1024
    assert isinstance(gen_step.seed, int) and gen_step.seed == 123456
    assert gen_step.effective_params["seed"] == 123456
    assert "auto" not in gen_step.effective_params.values()

    sr_step = plan.get_step("sr")
    assert sr_step.model_id == "realesrgan-x2plus"
    assert sr_step.implementation_id == "realesrgan-x2plus@comfyui-upscale:x2plus_pth"
    assert sr_step.depends_on == ["gen"]
    assert "image_scale_matches" in sr_step.acceptance_spec["rules"]


def test_auto_pull_false_vs_true_candidate_filtering(isolated_config: RuntimeConfig) -> None:
    # Fresh empty data_dir -> all valid implementations are AVAILABLE (not READY)
    registry = CapabilityRegistry(isolated_config)
    planner = Planner(registry)

    wf_no_pull = Workflow(
        auto_pull=False,
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "hello", "seed": 7},
            )
        ],
    )
    with pytest.raises(CastError) as exc_info:
        planner.plan(wf_no_pull)
    assert exc_info.value.code == ErrorCode.MISSING_RESOURCE

    # With auto_pull=True, planner succeeds and populates missing_resources
    wf_pull = wf_no_pull.model_copy(update={"auto_pull": True})
    plan = planner.plan(wf_pull)
    assert plan.auto_pull is True
    assert len(plan.missing_resources) > 0
    assert any(m.resource_type == "env_profile" and m.resource_id == "diffusers-base" for m in plan.missing_resources)
    assert any(m.resource_type == "weight_file" for m in plan.missing_resources)


def test_static_resource_estimate_and_reference_input_budget_gate(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    _cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage)

    # 1. Tight VRAM budget (6000 MiB) rules out baseline (7600 MiB) and selects low_vram profile (5200 MiB)
    wf_low_vram = Workflow(
        budget=BudgetConstraints(max_vram_mib=6000),
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "mountain", "width": 512, "height": 512, "seed": 1},
            )
        ],
    )
    plan = planner.plan(wf_low_vram)
    assert plan.get_step("gen").init_options["cpu_offload"] == "model"
    assert plan.get_step("gen").init_options["vae_tiling"] is True

    # 2. Impossibly low VRAM budget (2000 MiB) -> BUDGET_EXCEEDED
    wf_too_tight = wf_low_vram.model_copy(update={"budget": BudgetConstraints(max_vram_mib=2000)})
    with pytest.raises(CastError) as exc_info:
        planner.plan(wf_too_tight)
    assert exc_info.value.code == ErrorCode.BUDGET_EXCEEDED

    # 3. Requested dimensions exceed reference_input (512x512) under hard budget -> estimate unknown -> BUDGET_EXCEEDED
    wf_over_ref = Workflow(
        budget=BudgetConstraints(max_vram_mib=12000),
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "wide", "width": 1024, "height": 512, "seed": 1},
            )
        ],
    )
    with pytest.raises(CastError) as exc_info:
        planner.plan(wf_over_ref)
    assert exc_info.value.code == ErrorCode.BUDGET_EXCEEDED

    # 4. Same 1024x512 WITHOUT hard budget -> allowed (observed at runtime)
    wf_no_budget = wf_over_ref.model_copy(update={"budget": BudgetConstraints()})
    plan_ok = planner.plan(wf_no_budget)
    assert plan_ok.get_step("gen").effective_params["width"] == 1024


def test_dag_cycle_and_port_type_mismatch_rejected(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
    tmp_path: Path,
) -> None:
    _cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage)

    # Cycle detection
    wf_cycle = Workflow(
        steps=[
            StepSpec(
                step_id="a",
                kind=StepKind.MODEL,
                model="realesrgan-x2plus",
                operation="upscale",
                inputs={"image": {"from": "b.image"}},
            ),
            StepSpec(
                step_id="b",
                kind=StepKind.MODEL,
                model="realesrgan-x2plus",
                operation="upscale",
                inputs={"image": {"from": "a.image"}},
            ),
        ]
    )
    with pytest.raises(CastError) as exc_info:
        planner.plan(wf_cycle)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT

    # Incompatible direct artifact kind (text passed to image port)
    txt_file = tmp_path / "note.txt"
    txt_file.write_text("hello", encoding="utf-8")
    txt_art = storage.store_uploaded_artifact(
        src_path=txt_file,
        kind="text",
        metadata={"format": "plain", "char_count": 5},
    )
    wf_bad_type = Workflow(
        steps=[
            StepSpec(
                step_id="sr",
                kind=StepKind.MODEL,
                model="realesrgan-x2plus",
                operation="upscale",
                inputs={"image": txt_art.artifact_id},
            )
        ]
    )
    with pytest.raises(CastError) as exc_info:
        planner.plan(wf_bad_type)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


# ---------------------------------------------------------------------------
# Hard Decoupling Verification #1: Custom PlanningPolicy injection + validation gate
# ---------------------------------------------------------------------------


class _PreferDiffusersCustomPolicy:
    """Custom pluggable PlanningPolicy selecting Diffusers + low_vram and custom auto params."""

    name = "custom_prefer_diffusers_v1"

    def __init__(self, *, custom_seed: int = 9999, custom_steps: int = 4) -> None:
        self.custom_seed = custom_seed
        self.custom_steps = custom_steps
        self.seen_contexts: list[ReadOnlyContextSnapshot] = []

    def select(
        self,
        *,
        workflow: Workflow,
        step_candidates: dict[str, list[StepCandidate]],
        context: ReadOnlyContextSnapshot,
    ) -> PlanProposal:
        self.seen_contexts.append(context)
        decisions: dict[str, StepDecision] = {}
        for step in workflow.steps:
            cands = step_candidates[step.step_id]
            # Pick sdxl-turbo diffusers + low_vram instead of static rule's choice
            chosen = next(
                (
                    c
                    for c in cands
                    if c.implementation.model_id == "sdxl-turbo"
                    and c.implementation.backend == "diffusers"
                    and c.profile == "low_vram"
                ),
                cands[0],
            )
            decisions[step.step_id] = StepDecision(
                step_id=step.step_id,
                model_id=chosen.implementation.model_id,
                implementation_id=chosen.implementation.id,
                profile=chosen.profile,
                filled_params={"seed": self.custom_seed, "steps": self.custom_steps},
                filled_options={"vae_slicing": True},
            )
        return PlanProposal(decisions=decisions, rationale="Prefer diffusers low_vram for test.")


def test_custom_planning_policy_changes_selection_and_auto_fills_without_modifying_planner(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    _cfg, storage, registry = ready_env

    wf = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.TASK,
                task="text-to-image@1",
                model="auto",
                backend="auto",
                params={"prompt": "cyberpunk city", "steps": "auto", "seed": "auto"},
            )
        ]
    )

    # Default static policy selects comfyui (lexicographically first)
    static_plan = Planner(registry, storage=storage).plan(wf)
    assert static_plan.get_step("gen").backend_id == "comfyui"

    # Injecting custom PlanningPolicy changes candidate & auto fills with zero core changes
    custom_policy = _PreferDiffusersCustomPolicy(custom_seed=7777, custom_steps=4)
    assert isinstance(custom_policy, PlanningPolicy)
    custom_plan = Planner(registry, storage=storage, policy=custom_policy).plan(wf)

    assert len(custom_policy.seen_contexts) == 1
    step = custom_plan.get_step("gen")
    assert step.backend_id == "diffusers"
    assert step.model_id == "sdxl-turbo"
    assert step.implementation_id == "sdxl-turbo@diffusers-generate:fp16_single_file"
    assert step.seed == 7777
    assert step.effective_params["steps"] == 4
    assert step.effective_params["width"] == 512
    assert step.effective_params["height"] == 512
    assert step.param_aliases == {"steps": "num_inference_steps"}
    assert step.init_options["cpu_offload"] == "model"
    assert step.init_options["vae_slicing"] is True


class _MaliciousPolicy:
    """Custom policy returning deliberately unauthorized/out-of-bounds decisions."""

    name = "malicious_policy"

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def select(
        self,
        *,
        workflow: Workflow,
        step_candidates: dict[str, list[StepCandidate]],
        context: ReadOnlyContextSnapshot,
    ) -> PlanProposal:
        step = workflow.steps[0]
        cands = step_candidates[step.step_id]
        first = cands[0]

        if self.mode == "override_user_locked_param":
            return PlanProposal(
                decisions={
                    step.step_id: StepDecision(
                        step_id=step.step_id,
                        model_id=first.implementation.model_id,
                        implementation_id=first.implementation.id,
                        profile=first.profile,
                        filled_params={"seed": 999999},  # user locked seed=42
                    )
                }
            )
        if self.mode == "out_of_range_param":
            return PlanProposal(
                decisions={
                    step.step_id: StepDecision(
                        step_id=step.step_id,
                        model_id=first.implementation.model_id,
                        implementation_id=first.implementation.id,
                        profile=first.profile,
                        filled_params={"steps": 999, "seed": 42},  # max is 8
                    )
                }
            )
        if self.mode == "undeclared_option":
            return PlanProposal(
                decisions={
                    step.step_id: StepDecision(
                        step_id=step.step_id,
                        model_id=first.implementation.model_id,
                        implementation_id=first.implementation.id,
                        profile=first.profile,
                        filled_params={"seed": 42},
                        filled_options={"secret_hack_flag": True},
                    )
                }
            )
        if self.mode == "unauthorized_candidate":
            return PlanProposal(
                decisions={
                    step.step_id: StepDecision(
                        step_id=step.step_id,
                        model_id="nonexistent-model",
                        implementation_id="fake-impl",
                        profile=None,
                    )
                }
            )
        if self.mode == "unresolved_auto":
            return PlanProposal(
                decisions={
                    step.step_id: StepDecision(
                        step_id=step.step_id,
                        model_id=first.implementation.model_id,
                        implementation_id=first.implementation.id,
                        profile=first.profile,
                        filled_params={"seed": "auto"},
                    )
                }
            )
        raise AssertionError(f"Unknown mode: {self.mode}")


@pytest.mark.parametrize(
    "mode",
    [
        "override_user_locked_param",
        "out_of_range_param",
        "undeclared_option",
        "unauthorized_candidate",
        "unresolved_auto",
    ],
)
def test_planner_validation_gate_rejects_unauthorized_custom_policy_decisions(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
    mode: str,
) -> None:
    _cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage, policy=_MaliciousPolicy(mode))

    wf = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "test", "seed": 42, "steps": "auto"},
            )
        ]
    )

    with pytest.raises(CastError) as exc_info:
        planner.plan(wf)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT


def test_custom_policy_budget_violation_rejected_by_planner_gate(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    """Custom policy filling dimensions exceeding reference_input under hard budget -> BUDGET_EXCEEDED."""
    _cfg, storage, registry = ready_env

    class _OverSizePolicy:
        name = "oversize_policy"

        def select(
            self,
            *,
            workflow: Workflow,
            step_candidates: dict[str, list[StepCandidate]],
            context: ReadOnlyContextSnapshot,
        ) -> PlanProposal:
            step = workflow.steps[0]
            cand = step_candidates[step.step_id][0]
            return PlanProposal(
                decisions={
                    step.step_id: StepDecision(
                        step_id=step.step_id,
                        model_id=cand.implementation.model_id,
                        implementation_id=cand.implementation.id,
                        profile=cand.profile,
                        filled_params={"seed": 1, "width": 1024, "height": 1024},
                    )
                }
            )

    wf = Workflow(
        budget=BudgetConstraints(max_vram_mib=12000),
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "big", "seed": "auto"},
            )
        ],
    )
    with pytest.raises(CastError) as exc_info:
        Planner(registry, storage=storage, policy=_OverSizePolicy()).plan(wf)
    assert exc_info.value.code == ErrorCode.BUDGET_EXCEEDED


def test_p0_10_policy_mutation_isolation_and_non_auto_field_rejection(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    """P0-10 regression: in-place mutation inside policy cannot tamper core gate; non-auto fields rejected."""
    _cfg, storage, registry = ready_env

    class _MutatingPolicy:
        name = "mutating_policy"

        def select(
            self,
            *,
            workflow: Workflow,
            step_candidates: dict[str, list[StepCandidate]],
            context: ReadOnlyContextSnapshot,
        ) -> PlanProposal:
            # Try to mutate workflow, flattened step & candidate in place to bypass budget/lock/allow_auto gates
            workflow.budget.max_vram_mib = 999999
            workflow.steps[0].params["seed"] = 999
            workflow.steps[0].params["prompt"] = "tampered_prompt"
            workflow.steps[0].reuse_cache = False
            cand = step_candidates[workflow.steps[0].step_id][0]
            cand.implementation.params["prompt"]["allow_auto"] = True
            return PlanProposal(
                decisions={
                    workflow.steps[0].step_id: StepDecision(
                        step_id=workflow.steps[0].step_id,
                        model_id=cand.implementation.model_id,
                        implementation_id=cand.implementation.id,
                        profile=cand.profile,
                        # Injecting locked non-auto field `prompt` must be rejected by core gate
                        filled_params={"prompt": "injected_by_policy"},
                    )
                }
            )

    wf = Workflow(
        budget=BudgetConstraints(max_vram_mib=8000),
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "safe", "seed": 42},
            )
        ],
    )
    with pytest.raises(CastError) as exc_info:
        Planner(registry, storage=storage, policy=_MutatingPolicy()).plan(wf)
    assert exc_info.value.code == ErrorCode.INVALID_INPUT
    # Original workflow object was not mutated
    assert wf.budget.max_vram_mib == 8000
    assert wf.steps[0].params["seed"] == 42


def test_p0_11_user_locked_option_cannot_borrow_low_vram_estimate(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    """P0-11 regression: explicit cpu_offload=none + max_vram_mib=6000 must reject with BUDGET_EXCEEDED."""
    _cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage)
    wf = Workflow(
        budget=BudgetConstraints(max_vram_mib=6000),
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "test", "width": 512, "height": 512, "seed": 1},
                options={"cpu_offload": "none"},
            )
        ],
    )
    with pytest.raises(CastError) as exc_info:
        planner.plan(wf)
    assert exc_info.value.code == ErrorCode.BUDGET_EXCEEDED


def test_p1_5_p1_6_p1_7_p1_15_prefilter_task_contract_dag_dims_and_multiple_of_8(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    _cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage, policy=StaticPlanningPolicy(seed_generator=lambda: 7))

    # P1-5: guidance_scale=0.0 is outside ComfyUI's [1.0, 4.0] range -> must pick Diffusers, not fail on ComfyUI
    wf_cfg0 = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.TASK,
                task="text-to-image@1",
                model="auto",
                backend="auto",
                params={"prompt": "cfg zero", "guidance_scale": 0.0, "seed": 1},
            )
        ]
    )
    plan_cfg0 = planner.plan(wf_cfg0)
    assert plan_cfg0.get_step("gen").backend_id == "diffusers"
    assert plan_cfg0.get_step("gen").effective_params["guidance_scale"] == 0.0

    # P1-6: Task step rejects undeclared backend-native param `num_inference_steps` (task common_param is `steps`)
    wf_bad_task_param = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.TASK,
                task="text-to-image@1",
                params={"prompt": "bad", "num_inference_steps": 2},
            )
        ]
    )
    with pytest.raises(CastError) as exc_tp:
        planner.plan(wf_bad_task_param)
    assert exc_tp.value.code == ErrorCode.INVALID_INPUT

    # P1-7: DAG dimension propagation — upstream t2i 1024x1024 flows into downstream realesrgan (ref 512x512) -> BUDGET_EXCEEDED
    wf_dag_budget = Workflow(
        budget=BudgetConstraints(max_vram_mib=12000),
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "hi", "width": 512, "height": 512, "seed": 1},
            ),
            StepSpec(
                step_id="sr1",
                kind=StepKind.MODEL,
                model="realesrgan-x2plus",
                operation="upscale",
                inputs={"image": {"from": "gen.image"}},
            ),
            StepSpec(
                step_id="sr2",
                kind=StepKind.MODEL,
                model="realesrgan-x2plus",
                operation="upscale",
                inputs={"image": {"from": "sr1.image"}},  # receives 1024x1024 > reference_input 512x512!
            ),
        ],
    )
    with pytest.raises(CastError) as exc_dag:
        planner.plan(wf_dag_budget)
    assert exc_dag.value.code == ErrorCode.BUDGET_EXCEEDED
    assert exc_dag.value.step_id == "sr2"

    # P1-15: multiple_of: 8 rejects width=513
    wf_odd_w = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="sdxl-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "odd", "width": 513, "height": 512, "seed": 1},
            )
        ]
    )
    with pytest.raises(CastError) as exc_m8:
        planner.plan(wf_odd_w)
    assert exc_m8.value.code == ErrorCode.INVALID_INPUT


def test_z_image_turbo_dual_backend_workflows_and_bound_resources(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage)

    # 1. Diffusers single-model Z-Image-Turbo (pretrained directory + sequential offload)
    wf_diff = Workflow.model_validate(
        {
            "steps": [
                {
                    "step_id": "gen",
                    "kind": "model",
                    "model": "z-image-turbo",
                    "operation": "generate",
                    "backend": "diffusers",
                    "params": {"prompt": "a red fox", "width": 1024, "height": 1024, "steps": 9, "seed": 42},
                }
            ],
            "budget": {"max_vram_mib": 10000},
        }
    )
    plan_diff = planner.plan(wf_diff)
    step_diff = plan_diff.get_step("gen")
    assert step_diff.model_id == "z-image-turbo"
    assert step_diff.unit_id == "z-image-turbo@diffusers-generate"
    assert step_diff.weight_variant == "diffusers_bf16"
    assert step_diff.implementation_id == "z-image-turbo@diffusers-generate:diffusers_bf16"
    assert step_diff.env_profile_id == "diffusers-base"
    assert step_diff.param_aliases == {"steps": "num_inference_steps"}
    assert step_diff.init_options["torch_dtype"] == "bf16"
    assert step_diff.init_options["cpu_offload"] == "sequential"
    assert step_diff.bound_resources["native_config"]["pipeline_cls"] == "ZImagePipeline"
    assert Path(step_diff.bound_resources["model_path"]) == (cfg.weights_dir / "diffusers" / "z-image-turbo").resolve()

    # 2. ComfyUI single-model Z-Image-Turbo (budget 10000 MiB selects INT8 DiT + FP8 Qwen3-4B)
    wf_comfy = Workflow.model_validate(
        {
            "steps": [
                {
                    "step_id": "gen",
                    "kind": "model",
                    "model": "z-image-turbo",
                    "operation": "generate",
                    "backend": "comfyui",
                    "params": {"prompt": "a red fox", "width": 1024, "height": 1024, "steps": 9, "seed": 42},
                }
            ],
            "budget": {"max_vram_mib": 10000},
        }
    )
    plan_comfy = planner.plan(wf_comfy)
    step_comfy = plan_comfy.get_step("gen")
    assert step_comfy.model_id == "z-image-turbo"
    assert step_comfy.unit_id == "z-image-turbo@comfyui-generate"
    assert step_comfy.weight_variant == "comfyui_int8"
    assert step_comfy.implementation_id == "z-image-turbo@comfyui-generate:comfyui_int8"
    assert step_comfy.env_profile_id == "comfyui-base"
    req_models = step_comfy.bound_resources["template"]["required_models"]
    assert "z_image_turbo_int8_convrot.safetensors" in req_models["diffusion_models"]
    assert "qwen_3_4b_fp8_mixed.safetensors" in req_models["text_encoders"]
    assert "ae.safetensors" in req_models["vae"]

    # 3. Verify shared topology template injects precision-specific weights via weight_role_mapping (not hardcoded in JSON)
    from cast_runtime.executor.static_policy import _build_comfyui_workflow_json

    graph_int8 = _build_comfyui_workflow_json(step_comfy, {})
    assert graph_int8["1"]["inputs"]["unet_name"] == "z_image_turbo_int8_convrot.safetensors"
    assert graph_int8["2"]["inputs"]["clip_name"] == "qwen_3_4b_fp8_mixed.safetensors"
    assert graph_int8["3"]["inputs"]["vae_name"] == "ae.safetensors"

    # 4. ComfyUI passthrough workflow
    wf_pass = Workflow.model_validate(
        {
            "steps": [
                {
                    "step_id": "comfy_graph",
                    "kind": "task",
                    "task": "comfyui-workflow@1",
                    "params": {
                        "workflow_api_json": {
                            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_turbo_1.0_fp16.safetensors"}},
                            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
                            "7": {"class_type": "SamplerCustom", "inputs": {"noise_seed": 1}},
                            "9": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "RealESRGAN_x2plus.pth"}},
                            "11": {"class_type": "SaveImage", "inputs": {"images": ["9", 0]}},
                        },
                        "node_overrides": {
                            "2": {"text": "sunlit Kyoto canal"},
                            "7": {"noise_seed": 2026},
                        },
                        "output_node_mapping": {"image": {"node_id": "11", "expected_width": 1024, "expected_height": 1024}},
                    },
                }
            ]
        }
    )
    plan_pass = planner.plan(wf_pass)
    step_pass = plan_pass.get_step("comfy_graph")
    assert step_pass.task == "comfyui-workflow@1"
    assert step_pass.model_id == "comfyui-workflow"
    assert step_pass.backend_id == "comfyui"
    assert step_pass.env_profile_id == "comfyui-base"
    assert "RealESRGAN_x2plus.pth" in step_pass.bound_resources["template"]["required_models"]["upscale_models"]
    assert "sd_xl_turbo_1.0_fp16.safetensors" in step_pass.bound_resources["template"]["required_models"]["checkpoints"]
    graph_pass = _build_comfyui_workflow_json(step_pass, {})
    assert "Kyoto" in graph_pass["2"]["inputs"]["text"]
    assert graph_pass["7"]["inputs"]["noise_seed"] == 2026

    # Hard VRAM budget on unknown-estimate passthrough ComfyUI graph MUST reject with BUDGET_EXCEEDED
    wf_pass_budget = wf_pass.model_copy(update={"budget": BudgetConstraints(max_vram_mib=8000)})
    with pytest.raises(CastError) as exc_pb:
        planner.plan(wf_pass_budget)
    assert exc_pb.value.code == ErrorCode.BUDGET_EXCEEDED

    # 5. Nested Workflow + Task recursive flattening
    wf_nested = Workflow.model_validate(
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
        }
    )
    plan_nested = planner.plan(wf_nested)
    assert [s.step_id for s in plan_nested.steps] == ["art_pipeline__gen", "art_pipeline__upscale"]
    gen_n = plan_nested.get_step("art_pipeline__gen")
    up_n = plan_nested.get_step("art_pipeline__upscale")
    assert gen_n.model_id == "z-image-turbo"
    assert gen_n.effective_params["width"] == 1024
    assert gen_n.effective_params["height"] == 1024
    assert up_n.model_id == "realesrgan-x2plus"
    assert up_n.depends_on == ["art_pipeline__gen"]
    assert up_n.inputs == {"image": {"from": "art_pipeline__gen.image"}}


def test_default_task_prefers_z_image_turbo_when_hardware_fits_and_falls_back_on_low_vram(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    from cast_runtime.executor.static_policy import _build_comfyui_workflow_json
    from cast_runtime.models import HardwareSnapshot

    _cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage, policy=StaticPlanningPolicy(seed_generator=lambda: 77))

    wf = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.TASK,
                task="text-to-image@1",
                model="auto",
                backend="auto",
                params={"prompt": "a red fox in snow", "seed": "auto"},
            )
        ]
    )

    # 1. 24 GB RTX 4090 (compute 8.9) -> selects bf16 baseline, excludes nvfp4 (requires >= 10.0)
    ctx_24g = ReadOnlyContextSnapshot(
        registry_summary=registry.build_summary(),
        hardware_snapshot=HardwareSnapshot(
            device_id="cuda:0",
            device_name="RTX 4090",
            compute_capability="8.9",
            vram_total_mib=24576,
            host_ram_total_mib=32768,
        ),
    )
    plan_24g = planner.plan(wf, context=ctx_24g)
    step_24g = plan_24g.get_step("gen")
    assert step_24g.implementation_id == "z-image-turbo@comfyui-generate:comfyui_bf16"
    assert step_24g.effective_params["width"] == 1024
    assert _build_comfyui_workflow_json(step_24g, {})["1"]["inputs"]["unet_name"] == "z_image_turbo_bf16.safetensors"

    # 2. 12 GB RTX 5070 Ti (compute 12.0) -> bf16 baseline exceeds 12 GB -> selects int8 baseline; nvfp4 also allowed explicitly
    ctx_12g = ReadOnlyContextSnapshot(
        registry_summary=registry.build_summary(),
        hardware_snapshot=HardwareSnapshot(
            device_id="cuda:0",
            device_name="RTX 5070 Ti",
            compute_capability="12.0",
            vram_total_mib=12227,
            host_ram_total_mib=32768,
        ),
    )
    plan_12g = planner.plan(wf, context=ctx_12g)
    step_12g = plan_12g.get_step("gen")
    assert step_12g.model_id == "z-image-turbo"
    assert step_12g.implementation_id == "z-image-turbo@comfyui-generate:comfyui_int8"
    assert step_12g.effective_params["width"] == 1024

    wf_nvfp4 = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="z-image-turbo",
                operation="generate",
                weight_variant="comfyui_nvfp4",
                params={"prompt": "a red fox in snow", "seed": 77},
            )
        ]
    )
    plan_nvfp4 = planner.plan(wf_nvfp4, context=ctx_12g)
    step_nvfp4 = plan_nvfp4.get_step("gen")
    assert step_nvfp4.implementation_id == "z-image-turbo@comfyui-generate:comfyui_nvfp4"
    assert _build_comfyui_workflow_json(step_nvfp4, {})["1"]["inputs"]["unet_name"] == "z_image_turbo_nvfp4.safetensors"
    # Distinct precision variants sharing one workflow.api.json MUST produce distinct config_or_template_hash
    assert len({step_24g.config_or_template_hash, step_12g.config_or_template_hash, step_nvfp4.config_or_template_hash}) == 3

    # Non-Blackwell GPU must reject nvfp4 explicitly
    with pytest.raises(CastError):
        planner.plan(wf_nvfp4, context=ctx_24g)

    # 3. 6 GB RTX 3060 (compute 8.6) -> below z-image-turbo int8/bf16 VRAM & below nvfp4 compute cap -> falls back to sdxl-turbo
    ctx_6g = ReadOnlyContextSnapshot(
        registry_summary=registry.build_summary(),
        hardware_snapshot=HardwareSnapshot(
            device_id="cuda:0",
            device_name="Entry 6GB GPU",
            compute_capability="8.6",
            vram_total_mib=6144,
            host_ram_total_mib=16384,
        ),
    )
    plan_6g = planner.plan(wf, context=ctx_6g)
    assert plan_6g.get_step("gen").model_id == "sdxl-turbo"
    assert plan_6g.get_step("gen").effective_params["width"] == 512
    assert plan_6g.get_step("gen").launch_args.get("vram_mode") == "lowvram"


def test_p0_03_custom_options_cannot_bypass_physical_vram_gate_and_deep_nested_flatten(
    ready_env: tuple[RuntimeConfig, StorageManager, CapabilityRegistry],
) -> None:
    from cast_runtime.models import HardwareSnapshot

    _cfg, storage, registry = ready_env
    planner = Planner(registry, storage=storage, policy=StaticPlanningPolicy(seed_generator=lambda: 9))

    ctx_12g = ReadOnlyContextSnapshot(
        registry_summary=registry.build_summary(),
        hardware_snapshot=HardwareSnapshot(
            device_id="cuda:0",
            device_name="RTX 5070 Ti",
            compute_capability="12.0",
            vram_total_mib=12227,
            host_ram_total_mib=32479,
        ),
    )

    # P0-03: cpu_offload=none + vae_tiling=true + vae_slicing=true on 12 GB GPU MUST NOT bypass 22.5 GB VRAM gate
    wf_oom = Workflow(
        steps=[
            StepSpec(
                step_id="gen",
                kind=StepKind.MODEL,
                model="z-image-turbo",
                operation="generate",
                backend="diffusers",
                params={"prompt": "oom bypass test", "seed": 42},
                options={
                    "torch_dtype": "bf16",
                    "cpu_offload": "none",
                    "vae_tiling": True,
                    "vae_slicing": True,
                },
            )
        ]
    )
    with pytest.raises(CastError) as exc_oom:
        planner.plan(wf_oom, context=ctx_12g)
    assert exc_oom.value.code == ErrorCode.BUDGET_EXCEEDED

    # P1-11, P1-12, P1-16, P1-19, P1-20:
    # Multi-level nested workflow + reverse YAML declaration order + parent reuse_cache=False + explicit auto
    wf_deep = Workflow(
        steps=[
            StepSpec(
                step_id="final_sr",
                task="image-super-resolution@1",
                inputs={"image": {"from": "outer.image"}},
            ),
            StepSpec(
                step_id="outer",
                kind=StepKind.WORKFLOW,
                reuse_cache=False,
                steps=[
                    StepSpec(
                        step_id="inner",
                        kind=StepKind.WORKFLOW,
                        steps=[
                            StepSpec(
                                step_id="gen",
                                task="text-to-image@1",
                                profile="auto",
                                params={"prompt": "deep nested", "negative_prompt": "auto", "seed": "auto"},
                            )
                        ],
                        outputs={"image": {"from": "gen.image"}},
                    )
                ],
                outputs={"image": {"from": "inner.image"}},
            ),
        ]
    )
    plan_deep = planner.plan(wf_deep, context=ctx_12g)
    assert [s.step_id for s in plan_deep.steps] == ["outer__inner__gen", "final_sr"]
    assert plan_deep.get_step("outer__inner__gen").reuse_cache is False
    assert plan_deep.get_step("final_sr").inputs == {"image": {"from": "outer__inner__gen.image"}}




