"""Unified Planner: recursive flatten -> hard candidate filtering -> pluggable PlanningPolicy -> freeze gate."""

from __future__ import annotations

import copy
import platform
import re
from collections import deque
from typing import Any

from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import (
    ArtifactRecord,
    BudgetConstraints,
    CandidateDiagnostic,
    ExecutionPlan,
    FrozenStep,
    HardwareSnapshot,
    MissingResource,
    ReadinessStatus,
    ReadOnlyContextSnapshot,
    StepKind,
    StepSpec,
    Workflow,
    sha256_bytes,
    sha256_json,
)
from cast_runtime.planner.policy import PlanProposal, PlanningPolicy, StepCandidate, StepDecision
from cast_runtime.planner.static_policy import StaticPlanningPolicy
from cast_runtime.registry.registry import CapabilityRegistry
from cast_runtime.registry.schemas import (
    BackendManifest,
    ImplementationSpec,
    RecipeCandidateSelector,
    TaskManifest,
    TaskRecipeManifest,
)
from cast_runtime.storage.store import StorageManager

_MAX_FLATTEN_DEPTH = 16
_SAFE_PORT_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_RESIDENCY_OPTION_KEYS: frozenset[str] = frozenset({"cpu_offload", "vram_mode", "torch_dtype"})


def _validate_step_id(step_id: str) -> None:
    if not isinstance(step_id, str) or not step_id.strip():
        raise CastError(ErrorCode.INVALID_INPUT, "Step 'step_id' must be a non-empty string.")
    if step_id == "$input" or "." in step_id or "__" in step_id:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Invalid step_id {step_id!r}: cannot equal '$input' or contain '.' or '__'.",
            step_id=step_id,
        )

_COMFYUI_MODEL_LOADERS: dict[str, list[tuple[str, str]]] = {
    "CheckpointLoaderSimple": [("ckpt_name", "checkpoints")],
    "CheckpointLoader": [("ckpt_name", "checkpoints")],
    "UNETLoader": [("unet_name", "diffusion_models")],
    "CLIPLoader": [("clip_name", "text_encoders")],
    "DualCLIPLoader": [("clip_name1", "text_encoders"), ("clip_name2", "text_encoders")],
    "VAELoader": [("vae_name", "vae")],
    "UpscaleModelLoader": [("model_name", "upscale_models")],
    "LoraLoader": [("lora_name", "loras")],
    "LoraLoaderModelOnly": [("lora_name", "loras")],
    "ControlNetLoader": [("control_net_name", "controlnet")],
}

_COMFYUI_OUTPUT_NODE_TYPES: frozenset[str] = frozenset(
    {
        "SaveImage",
        "PreviewImage",
        "SaveAnimatedWEBP",
        "SaveAnimatedPNG",
        "VHS_VideoCombine",
    }
)


def _parse_input_ref(value: str | dict[str, str]) -> tuple[str | None, str | None, str | None]:
    """Return (artifact_id, upstream_step_id, upstream_port)."""
    if isinstance(value, str):
        return value, None, None
    if isinstance(value, dict) and "from" in value and isinstance(value["from"], str):
        raw = value["from"]
        if "." not in raw:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Invalid step reference {raw!r}; expected '<step_id>.<port>'.",
            )
        src_step, src_port = raw.split(".", 1)
        return None, src_step, src_port
    raise CastError(
        ErrorCode.INVALID_INPUT,
        f"Invalid input binding {value!r}; expected artifact_id string or {{'from': '<step>.<port>'}}.",
    )


def _topological_sort(steps: list[StepSpec]) -> tuple[list[StepSpec], dict[str, list[str]]]:
    if not steps:
        raise CastError(ErrorCode.INVALID_INPUT, "Workflow must contain at least one step.")

    by_id: dict[str, StepSpec] = {}
    for step in steps:
        if step.step_id in by_id:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Duplicate step_id {step.step_id!r} in workflow.",
                step_id=step.step_id,
            )
        by_id[step.step_id] = step

    depends_on: dict[str, list[str]] = {s.step_id: [] for s in steps}
    adj: dict[str, list[str]] = {s.step_id: [] for s in steps}
    in_degree: dict[str, int] = {s.step_id: 0 for s in steps}

    for step in steps:
        seen_deps: set[str] = set()
        for _port, binding in step.inputs.items():
            _aid, src_step, _src_port = _parse_input_ref(binding)
            if src_step is not None:
                if src_step not in by_id:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Step {step.step_id!r} references unknown upstream step {src_step!r}.",
                        step_id=step.step_id,
                    )
                if src_step == step.step_id:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Step {step.step_id!r} cannot depend on itself.",
                        step_id=step.step_id,
                    )
                if src_step not in seen_deps:
                    seen_deps.add(src_step)
                    depends_on[step.step_id].append(src_step)
                    adj[src_step].append(step.step_id)
                    in_degree[step.step_id] += 1

    queue = deque([s.step_id for s in steps if in_degree[s.step_id] == 0])
    ordered: list[StepSpec] = []
    while queue:
        sid = queue.popleft()
        ordered.append(by_id[sid])
        for nxt in adj[sid]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(steps):
        raise CastError(
            ErrorCode.INVALID_INPUT,
            "Workflow dependency graph contains a cycle.",
        )

    return ordered, depends_on


def _shape_compatible(expected: Any, actual: Any) -> bool:
    if expected is None:
        return True
    if not isinstance(expected, list) or not isinstance(actual, list):
        return expected == actual
    if len(expected) != len(actual):
        return False
    for exp_dim, act_dim in zip(expected, actual):
        if exp_dim is None:
            continue
        if exp_dim != act_dim:
            return False
    return True


def _check_port_types_compatible(
    *,
    registry: CapabilityRegistry,
    src_type_name: str,
    dst_type_name: str,
    src_metadata: dict[str, Any] | None = None,
) -> str | None:
    src_def = registry.get_artifact_type(src_type_name)
    dst_def = registry.get_artifact_type(dst_type_name)
    if src_def is None:
        return f"Unknown source artifact_type {src_type_name!r}"
    if dst_def is None:
        return f"Unknown destination artifact_type {dst_type_name!r}"
    if src_def.kind != dst_def.kind:
        return f"Artifact kind mismatch: {src_def.kind.value} -> {dst_def.kind.value}"

    effective_src = dict(src_def.constraints)
    if src_metadata:
        effective_src.update(src_metadata)
    dst_constraints = dst_def.constraints

    for key in dst_def.compatibility_keys:
        if key == "kind":
            continue
        if key in dst_constraints:
            exp_val = dst_constraints[key]
            if key not in effective_src:
                return f"Missing required compatibility key {key!r} for {dst_type_name!r}"
            act_val = effective_src[key]
            if key == "shape":
                if not _shape_compatible(exp_val, act_val):
                    return f"Tensor shape mismatch: expected {exp_val}, got {act_val}"
            elif act_val != exp_val:
                return f"Compatibility mismatch on {key!r}: expected {exp_val!r}, got {act_val!r}"
    return None


def _check_hardware_capacity_for_estimate(
    hardware: HardwareSnapshot,
    estimate: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Reject candidate profiles whose static VRAM/RAM requirement exceeds detected host capacity."""
    if not estimate:
        return True, ""

    est_vram = estimate.get("vram_mib")
    if (
        est_vram is not None
        and hardware.vram_total_mib is not None
        and est_vram > hardware.vram_total_mib
    ):
        return (
            False,
            f"Estimated VRAM {est_vram} MiB exceeds device total VRAM ({hardware.vram_total_mib} MiB)",
        )

    est_ram = estimate.get("host_ram_mib")
    if (
        est_ram is not None
        and hardware.host_ram_total_mib is not None
        and est_ram > hardware.host_ram_total_mib
    ):
        return (
            False,
            f"Estimated host RAM {est_ram} MiB exceeds host total RAM ({hardware.host_ram_total_mib} MiB)",
        )

    return True, ""


def _check_budget_for_estimate(
    *,
    budget: BudgetConstraints,
    estimate: dict[str, Any] | None,
    requested_dims: dict[str, Any],
) -> tuple[bool, str]:
    """Enforce hard budget gates using static resource_estimate + reference_input."""
    needs_vram = budget.max_vram_mib is not None
    needs_ram = budget.max_host_ram_mib is not None
    if not needs_vram and not needs_ram:
        return True, ""

    if not estimate:
        return False, "Static resource_estimate is missing while hard budget is set"

    ref = estimate.get("reference_input") or {}
    for dim_key, req_val in requested_dims.items():
        if req_val is None or req_val == "auto":
            continue
        if dim_key in ref and ref[dim_key] is not None:
            if req_val > ref[dim_key]:
                return (
                    False,
                    f"Requested {dim_key}={req_val} exceeds resource_estimate reference_input "
                    f"{dim_key}={ref[dim_key]} (estimate unknown under hard budget)",
                )

    if needs_vram:
        est_vram = estimate.get("vram_mib")
        if est_vram is None:
            return False, "Static vram_mib estimate is unknown while budget.max_vram_mib is set"
        if est_vram > budget.max_vram_mib:
            return (
                False,
                f"Estimated VRAM {est_vram} MiB exceeds budget.max_vram_mib ({budget.max_vram_mib} MiB)",
            )

    if needs_ram:
        est_ram = estimate.get("host_ram_mib")
        if est_ram is None:
            return False, "Static host_ram_mib estimate is unknown while budget.max_host_ram_mib is set"
        if est_ram > budget.max_host_ram_mib:
            return (
                False,
                f"Estimated host RAM {est_ram} MiB exceeds budget.max_host_ram_mib ({budget.max_host_ram_mib} MiB)",
            )

    return True, ""


def _parse_compute_cap(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    parts = str(raw).strip().split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return None
    return (int(parts[0]), int(parts[1]))


def _check_hardware_requirements(
    backend: BackendManifest | None,
    hardware: HardwareSnapshot,
    target_device: str,
    impl_reqs: dict[str, Any] | None = None,
) -> str | None:
    reqs: dict[str, Any] = {}
    if backend is not None and backend.hardware_requirements:
        reqs.update(backend.hardware_requirements)
    if impl_reqs:
        reqs.update(impl_reqs)
    if not reqs:
        return None

    owner = backend.backend_id if backend is not None else "implementation"

    platforms = reqs.get("platforms")
    if isinstance(platforms, list) and platforms:
        cur_os = platform.system().lower()
        allowed_os = {str(p).lower() for p in platforms}
        if cur_os not in allowed_os:
            return f"Backend {owner!r} requires platform in {sorted(allowed_os)}, host is {cur_os!r}"

    accelerators = reqs.get("accelerators")
    if isinstance(accelerators, list) and accelerators:
        dev_prefix = target_device.split(":", 1)[0].lower()
        allowed_acc = {str(a).lower() for a in accelerators}
        if dev_prefix not in allowed_acc:
            return f"Backend {owner!r} requires accelerator in {sorted(allowed_acc)}, target is {target_device!r}"

    min_vram = reqs.get("min_vram_mib")
    if min_vram is not None and hardware.vram_total_mib is not None:
        if hardware.vram_total_mib < int(min_vram):
            return (
                f"Backend {owner!r} requires at least {min_vram} MiB VRAM, "
                f"device reports {hardware.vram_total_mib} MiB"
            )

    min_cc = _parse_compute_cap(reqs.get("min_compute_capability"))
    if min_cc is not None:
        host_cc = _parse_compute_cap(hardware.compute_capability)
        if host_cc is None:
            return (
                f"Implementation requires CUDA compute capability >= {reqs['min_compute_capability']}, "
                "but host compute capability is unknown"
            )
        if host_cc < min_cc:
            return (
                f"Implementation requires CUDA compute capability >= {reqs['min_compute_capability']}, "
                f"device reports {hardware.compute_capability}"
            )

    return None


def _validate_field_value(field_name: str, value: Any, spec: dict[str, Any], step_id: str) -> Any:
    if value == "auto":
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Unresolved 'auto' value remained for field {field_name!r} after policy selection.",
            step_id=step_id,
        )
    ftype = spec.get("type")
    if ftype == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Field {field_name!r} must be an integer, got {value!r}.",
                step_id=step_id,
            )
    elif ftype == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Field {field_name!r} must be a number, got {value!r}.",
                step_id=step_id,
            )
    elif ftype == "string":
        if not isinstance(value, str):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Field {field_name!r} must be a string, got {value!r}.",
                step_id=step_id,
            )
    elif ftype == "boolean":
        if not isinstance(value, bool):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Field {field_name!r} must be a boolean, got {value!r}.",
                step_id=step_id,
            )
    elif ftype == "object":
        if not isinstance(value, dict):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Field {field_name!r} must be an object, got {type(value).__name__}.",
                step_id=step_id,
            )

    if "enum" in spec and value not in spec["enum"]:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Field {field_name!r} value {value!r} is not in allowed enum {spec['enum']}.",
            step_id=step_id,
        )
    if "min" in spec and value < spec["min"]:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Field {field_name!r} value {value!r} is below min {spec['min']}.",
            step_id=step_id,
        )
    if "max" in spec and value > spec["max"]:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Field {field_name!r} value {value!r} exceeds max {spec['max']}.",
            step_id=step_id,
        )
    if "multiple_of" in spec and isinstance(value, int):
        step_mod = int(spec["multiple_of"])
        if step_mod > 0 and value % step_mod != 0:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Field {field_name!r} value {value} must be a multiple of {step_mod}.",
                step_id=step_id,
            )
    return value


def _options_conflict_with_profile(
    user_options: dict[str, Any], profile_cfg: dict[str, Any]
) -> bool:
    prof_opts = profile_cfg.get("options") or {}
    for k, uval in user_options.items():
        if str(k).startswith("__") or uval == "auto":
            continue
        if k in prof_opts and prof_opts[k] != uval:
            return True
    return False


def _resolve_estimate_for_effective_options(
    impl: ImplementationSpec,
    effective_options: dict[str, Any],
    selected_profile: str | None,
) -> dict[str, Any] | None:
    """Bind resource_estimate strictly to effective options so overridden presets never leak stale budgets."""
    if selected_profile and selected_profile in impl.profiles:
        pcfg = impl.profiles[selected_profile]
        popts = pcfg.get("options") or {}
        if all(effective_options.get(k) == v for k, v in popts.items()):
            return pcfg.get("resource_estimate") or impl.resource_estimate

    for _pname, pcfg in impl.profiles.items():
        popts = pcfg.get("options") or {}
        if popts and all(effective_options.get(k) == v for k, v in popts.items()):
            if pcfg.get("resource_estimate"):
                return pcfg["resource_estimate"]

    default_opts = {
        k: spec.get("default")
        for k, spec in impl.options.items()
        if "default" in spec and spec.get("default") != "auto"
    }
    if all(effective_options.get(k) == v for k, v in default_opts.items()):
        return impl.resource_estimate

    return None


def _conservative_capacity_estimate(
    impl: ImplementationSpec,
    effective_options: dict[str, Any],
    exact_estimate: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return an estimate for physical hardware capacity checks even when custom options miss exact profiles."""
    if exact_estimate is not None:
        return exact_estimate

    # Match all declared profiles that do not conflict with explicit residency options (e.g. cpu_offload=none).
    residency_user = {
        k: v
        for k, v in effective_options.items()
        if k in _RESIDENCY_OPTION_KEYS and v != "auto"
    }
    matched_ests: list[dict[str, Any]] = []
    for pcfg in impl.profiles.values():
        popts = pcfg.get("options") or {}
        if any(k in popts and popts[k] != v for k, v in residency_user.items()):
            continue
        est = pcfg.get("resource_estimate")
        if isinstance(est, dict):
            matched_ests.append(est)

    if matched_ests:
        return max(matched_ests, key=lambda e: int(e.get("vram_mib") or 0))
    return impl.resource_estimate


def _infer_step_output_dims(
    resolved_params: dict[str, Any],
    input_dims: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Infer deterministic output image dimensions for downstream reference_input budget checks."""
    out: dict[str, Any] = {}
    w = resolved_params.get("width")
    h = resolved_params.get("height")
    scale = resolved_params.get("scale")

    if isinstance(w, int) and isinstance(h, int):
        out["width"] = w
        out["height"] = h
    elif isinstance(input_dims.get("width"), int) and isinstance(input_dims.get("height"), int):
        factor = int(scale) if isinstance(scale, int) and scale > 0 else 1
        out["width"] = int(input_dims["width"]) * factor
        out["height"] = int(input_dims["height"]) * factor

    return {"image": out} if out else {}


def _inspect_comfyui_raw_graph(
    graph: dict[str, Any],
    node_overrides: dict[str, Any] | None = None,
    output_node_mapping: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, list[str]], dict[str, Any]]:
    """Inspect a raw ComfyUI API graph to derive required_nodes, required_models, and output ports."""
    if not isinstance(graph, dict) or not graph:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            "comfyui-workflow requires a non-empty workflow_api_json object.",
        )

    effective = copy.deepcopy(graph)
    if isinstance(node_overrides, dict):
        for nid, fields in node_overrides.items():
            sid = str(nid)
            if sid not in effective:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"node_overrides references unknown ComfyUI node {sid!r}.",
                )
            if not isinstance(fields, dict):
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"node_overrides for node {sid!r} must be a mapping of input fields.",
                )
            if isinstance(effective[sid], dict):
                effective[sid].setdefault("inputs", {}).update(fields)

    req_nodes: list[str] = []
    req_models: dict[str, list[str]] = {}
    auto_outputs: dict[str, Any] = {}

    for node_id, node in effective.items():
        if not isinstance(node, dict) or not node.get("class_type"):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Invalid ComfyUI node definition for node {node_id!r}: missing 'class_type'.",
            )
        ctype = str(node["class_type"])
        if ctype not in req_nodes:
            req_nodes.append(ctype)

        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        for field_name, folder in _COMFYUI_MODEL_LOADERS.get(ctype, ()):
            val = inputs.get(field_name)
            if isinstance(val, str) and val.strip():
                mlist = req_models.setdefault(folder, [])
                if val.strip() not in mlist:
                    mlist.append(val.strip())

        if ctype in _COMFYUI_OUTPUT_NODE_TYPES:
            port_name = "image" if not auto_outputs else f"image_{len(auto_outputs) + 1}"
            auto_outputs[port_name] = {"node_id": str(node_id)}

    resolved_outputs: dict[str, Any] = {}
    if isinstance(output_node_mapping, dict) and output_node_mapping:
        for port, spec in output_node_mapping.items():
            port_str = str(port)
            if not _SAFE_PORT_NAME_RE.match(port_str):
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Invalid output port name {port_str!r} in output_node_mapping.",
                )
            if isinstance(spec, str):
                target_nid = spec
                entry: dict[str, Any] = {"node_id": target_nid}
            elif isinstance(spec, dict) and spec.get("node_id"):
                target_nid = str(spec["node_id"])
                entry = dict(spec)
                entry["node_id"] = target_nid
            else:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Invalid output_node_mapping entry for port {port_str!r}: missing 'node_id'.",
                )
            if target_nid not in effective:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"output_node_mapping port {port_str!r} references unknown ComfyUI node {target_nid!r}.",
                )
            resolved_outputs[port_str] = entry
    else:
        resolved_outputs = auto_outputs

    if not resolved_outputs:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            "Could not infer any output node from workflow_api_json; provide output_node_mapping explicitly.",
        )

    return req_nodes, req_models, resolved_outputs


class Planner:
    """Unified pre-queue planner with recursive Flatten, pluggable PlanningPolicy, and freeze gate."""

    def __init__(
        self,
        registry: CapabilityRegistry,
        *,
        storage: StorageManager | None = None,
        policy: PlanningPolicy | None = None,
    ) -> None:
        self.registry = registry
        self.storage = storage
        self.policy: PlanningPolicy = policy or StaticPlanningPolicy()

    def plan(
        self,
        workflow: Workflow,
        *,
        context: ReadOnlyContextSnapshot | None = None,
        target_device: str | None = None,
    ) -> ExecutionPlan:
        ctx = context or ReadOnlyContextSnapshot(
            registry_summary=self.registry.build_summary(),
            hardware_snapshot=HardwareSnapshot(
                device_id=target_device or self.registry.config.device
            ),
        )
        device = target_device or ctx.hardware_snapshot.device_id or self.registry.config.device
        device_name = ctx.hardware_snapshot.device_name

        # Stage 0: Recursive Flatten (inline nested Workflows + multi-step Task Recipes) & topo-sort
        flat_steps, step_meta, root_exports = self._flatten_workflow(workflow.steps)
        ordered_steps, depends_on = _topological_sort(flat_steps)
        uploaded_artifacts = self._load_direct_artifacts(ordered_steps)

        # Stage 1: Hard-constraint candidate filtering per flattened atomic step
        diagnostics: list[CandidateDiagnostic] = []
        step_candidates: dict[str, list[StepCandidate]] = {}
        task_validated_params: dict[str, dict[str, Any]] = {}
        propagated_dims: dict[str, dict[str, dict[str, Any]]] = {}

        for step in ordered_steps:
            t_params = self._validate_task_contract_if_needed(step, step_meta.get(step.step_id) or {})
            task_validated_params[step.step_id] = t_params
            input_dims = self._requested_dimensions(
                step=step,
                step_params=t_params,
                uploaded_artifacts=uploaded_artifacts,
                propagated_dims=propagated_dims,
            )
            cands = self._filter_step_candidates(
                step=step,
                step_params=t_params,
                step_meta=step_meta.get(step.step_id) or {},
                workflow=workflow,
                uploaded_artifacts=uploaded_artifacts,
                requested_dims=input_dims,
                hardware=ctx.hardware_snapshot,
                target_device=device,
                diagnostics=diagnostics,
            )
            step_candidates[step.step_id] = cands

            seed_dims = dict(t_params)
            for k in ("width", "height", "scale"):
                if k not in seed_dims or seed_dims[k] == "auto":
                    vals = {
                        c.implementation.params.get(k, {}).get("default")
                        for c in cands
                        if k in c.implementation.params
                    }
                    if len(vals) == 1:
                        only = next(iter(vals))
                        if isinstance(only, int):
                            seed_dims[k] = only
            propagated_dims[step.step_id] = _infer_step_output_dims(seed_dims, input_dims)

        # Stage 2: Delegate whole-graph selection & `auto` filling to pluggable policy (deep-copied!)
        flat_workflow = workflow.model_copy(
            deep=True,
            update={"steps": [s.model_copy(deep=True) for s in ordered_steps]},
        )
        for s in flat_workflow.steps:
            cg = (step_meta.get(s.step_id) or {}).get("colocate_group")
            if cg:
                s.options["__colocate_group"] = cg
        policy_candidates = {
            sid: [c.model_copy(deep=True) for c in cands]
            for sid, cands in step_candidates.items()
        }
        policy_context = ctx.model_copy(deep=True)

        proposal: PlanProposal = self.policy.select(
            workflow=flat_workflow,
            step_candidates=policy_candidates,
            context=policy_context,
        )

        # Stage 3: Unified validation gate & ExecutionPlan freezing (against original core inputs only)
        frozen_steps, all_missing = self._validate_and_freeze(
            workflow=workflow,
            ordered_steps=ordered_steps,
            depends_on=depends_on,
            step_candidates=step_candidates,
            step_meta=step_meta,
            root_exports=root_exports,
            task_validated_params=task_validated_params,
            proposal=proposal,
            uploaded_artifacts=uploaded_artifacts,
            hardware=ctx.hardware_snapshot,
            target_device=device,
            diagnostics=diagnostics,
        )

        if all_missing:
            unpullable = [m for m in all_missing if not m.pullable]
            if not workflow.auto_pull:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    "Required weights or isolated environments are not ready and auto_pull is disabled.",
                    hint="Run `cast pull` or resubmit with auto_pull=true.",
                    details={"missing_resources": [m.model_dump(mode="json") for m in all_missing]},
                )
            if unpullable:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    "Some required resources have no pullable source.",
                    details={"missing_resources": [m.model_dump(mode="json") for m in unpullable]},
                )

        return ExecutionPlan(
            workflow_hash=workflow.normalized_hash(),
            target_device=device,
            device_name=device_name,
            auto_pull=workflow.auto_pull,
            missing_resources=all_missing,
            steps=frozen_steps,
            diagnostics=diagnostics,
        )

    # ------------------------------------------------------------------
    # Stage 0: Recursive Flatten (Workflow-in-Workflow & Multi-Step Recipes)
    # ------------------------------------------------------------------

    def _flatten_workflow(
        self,
        steps: list[StepSpec],
        *,
        prefix: str = "",
        parent_inputs: dict[str, str | dict[str, str]] | None = None,
        parent_reuse_cache: bool | None = None,
        colocate_group: str | None = None,
        depth: int = 0,
    ) -> tuple[list[StepSpec], dict[str, dict[str, Any]], dict[tuple[str, str], str | dict[str, str]]]:
        if depth > _MAX_FLATTEN_DEPTH:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Nested workflow flattening exceeded max depth ({_MAX_FLATTEN_DEPTH}); possible cycle.",
            )
        if not steps:
            raise CastError(ErrorCode.INVALID_INPUT, "Workflow must contain at least one step.")

        # Validate local step IDs and uniqueness before wiring (order-independent flattening).
        seen_local_ids: set[str] = set()
        for step in steps:
            _validate_step_id(step.step_id)
            if step.step_id in seen_local_ids:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Duplicate step_id {step.step_id!r} in workflow.",
                    step_id=step.step_id,
                )
            seen_local_ids.add(step.step_id)

        # Order-independent resolution: topo-sort sibling steps at this level first so
        # composite outputs are always registered before any downstream sibling references them.
        sibling_by_id = {s.step_id: s for s in steps}
        sibling_adj: dict[str, list[str]] = {s.step_id: [] for s in steps}
        sibling_indeg: dict[str, int] = {s.step_id: 0 for s in steps}
        for step in steps:
            seen_d: set[str] = set()
            for binding in step.inputs.values():
                _aid, src_step, _src_port = _parse_input_ref(binding)
                if src_step is not None and src_step != "$input" and src_step in sibling_by_id:
                    if src_step == step.step_id:
                        raise CastError(
                            ErrorCode.INVALID_INPUT,
                            f"Step {step.step_id!r} cannot depend on itself.",
                            step_id=step.step_id,
                        )
                    if src_step not in seen_d:
                        seen_d.add(src_step)
                        sibling_adj[src_step].append(step.step_id)
                        sibling_indeg[step.step_id] += 1
        sib_q = deque([s.step_id for s in steps if sibling_indeg[s.step_id] == 0])
        ordered_siblings: list[StepSpec] = []
        while sib_q:
            sid = sib_q.popleft()
            ordered_siblings.append(sibling_by_id[sid])
            for nxt in sibling_adj[sid]:
                sibling_indeg[nxt] -= 1
                if sibling_indeg[nxt] == 0:
                    sib_q.append(nxt)
        if len(ordered_siblings) != len(steps):
            raise CastError(ErrorCode.INVALID_INPUT, "Workflow DAG contains a cycle.")

        flat: list[StepSpec] = []
        meta: dict[str, dict[str, Any]] = {}
        # Maps local (step_id, output_port) -> resolved flattened binding {"from": "<leaf_id>.<port>"} or artifact_id
        output_redirects: dict[tuple[str, str], str | dict[str, str]] = {}

        def _rewrite_binding(
            binding: str | dict[str, str],
            *,
            step_id_for_err: str,
        ) -> str | dict[str, str]:
            aid, src_step, src_port = _parse_input_ref(binding)
            if aid is not None:
                return aid
            assert src_step is not None and src_port is not None
            if src_step == "$input":
                if not parent_inputs or src_port not in parent_inputs:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Nested step {step_id_for_err!r} references missing parent input port {src_port!r}.",
                        step_id=step_id_for_err,
                    )
                return copy.deepcopy(parent_inputs[src_port])
            if (src_step, src_port) in output_redirects:
                return copy.deepcopy(output_redirects[(src_step, src_port)])
            qualified = f"{prefix}{src_step}" if prefix else src_step
            return {"from": f"{qualified}.{src_port}"}

        for step in ordered_siblings:
            full_id = f"{prefix}{step.step_id}" if prefix else step.step_id
            kind = step.resolved_kind()
            effective_reuse = False if (parent_reuse_cache is False or step.reuse_cache is False) else True
            rewritten_inputs = {
                p: _rewrite_binding(b, step_id_for_err=full_id) for p, b in step.inputs.items()
            }

            # Case 1: Inline nested sub-workflow (Workflow composed of Workflows)
            if kind == StepKind.WORKFLOW:
                if not step.steps:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Nested workflow step {step.step_id!r} requires non-empty 'steps'.",
                        step_id=full_id,
                    )
                child_cgroup = (
                    f"coloc_{full_id}" if step.colocate == "in_process" else colocate_group
                )
                child_flat, child_meta, child_exports = self._flatten_workflow(
                    step.steps,
                    prefix=f"{full_id}__",
                    parent_inputs=rewritten_inputs,
                    parent_reuse_cache=effective_reuse,
                    colocate_group=child_cgroup,
                    depth=depth + 1,
                )
                flat.extend(child_flat)
                meta.update(child_meta)

                # Resolve parent's declared outputs recursively through child_exports (supports arbitrary nesting)
                exported_leaf_ids: set[str] = set()
                if step.outputs:
                    for out_port, spec in step.outputs.items():
                        _, c_step, c_port = _parse_input_ref(spec)
                        if c_step and c_port:
                            if c_step == "$input":
                                if c_port not in rewritten_inputs:
                                    raise CastError(
                                        ErrorCode.INVALID_INPUT,
                                        f"Nested workflow {step.step_id!r} output {out_port!r} references missing input {c_port!r}.",
                                        step_id=full_id,
                                    )
                                output_redirects[(step.step_id, out_port)] = copy.deepcopy(
                                    rewritten_inputs[c_port]
                                )
                            elif (c_step, c_port) in child_exports:
                                resolved = copy.deepcopy(child_exports[(c_step, c_port)])
                                output_redirects[(step.step_id, out_port)] = resolved
                                _, leaf_sid, _ = _parse_input_ref(resolved)
                                if leaf_sid:
                                    exported_leaf_ids.add(leaf_sid)
                            else:
                                leaf_sid = f"{full_id}__{c_step}"
                                output_redirects[(step.step_id, out_port)] = {
                                    "from": f"{leaf_sid}.{c_port}"
                                }
                                exported_leaf_ids.add(leaf_sid)
                elif child_flat:
                    last_child = child_flat[-1]
                    output_redirects[(step.step_id, "image")] = {"from": f"{last_child.step_id}.image"}
                    exported_leaf_ids.add(last_child.step_id)

                # Propagate parent-level acceptance rules to exposed output leaf steps
                if step.acceptance and exported_leaf_ids:
                    for cstep in flat:
                        if cstep.step_id in exported_leaf_ids:
                            for rule in step.acceptance:
                                if rule not in cstep.acceptance:
                                    cstep.acceptance.append(rule)
                continue

            # Case 2: Task step targeting an explicit multi-step Recipe (or only multi-step recipe)
            if kind == StepKind.TASK and step.task:
                task_obj = self.registry.get_task(step.task)
                multi_recipe = self._resolve_multi_step_recipe_if_any(step, task_obj)
                if multi_recipe is not None:
                    # Validate parent task contract once before distributing params to recipe sub-steps
                    validated_parent_params = self._validate_task_contract_if_needed(step, {})
                    child_cgroup = (
                        f"coloc_{full_id}"
                        if (multi_recipe.colocate == "in_process" or step.colocate == "in_process")
                        else colocate_group
                    )
                    exported_sub_ids: set[str] = set()
                    for out_port, spec in multi_recipe.outputs.items():
                        _, c_step, c_port = _parse_input_ref(spec)
                        if c_step and c_port:
                            leaf_sid = f"{full_id}__{c_step}"
                            output_redirects[(step.step_id, out_port)] = {
                                "from": f"{leaf_sid}.{c_port}"
                            }
                            exported_sub_ids.add(leaf_sid)

                    sub_specs: list[StepSpec] = []
                    for rstep in multi_recipe.steps:
                        sub_id = f"{full_id}__{rstep.step_id}"
                        sub_inputs: dict[str, str | dict[str, str]] = {}
                        for p, b in rstep.inputs.items():
                            aid, s_step, s_port = _parse_input_ref(b)
                            if aid is not None:
                                sub_inputs[p] = aid
                            elif s_step == "$input" and s_port:
                                if s_port not in rewritten_inputs:
                                    raise CastError(
                                        ErrorCode.INVALID_INPUT,
                                        f"Recipe {multi_recipe.recipe_id!r} requires input port {s_port!r}.",
                                        step_id=full_id,
                                    )
                                sub_inputs[p] = copy.deepcopy(rewritten_inputs[s_port])
                            elif s_step and s_port:
                                sub_inputs[p] = {"from": f"{full_id}__{s_step}.{s_port}"}

                        sub_step = StepSpec(
                            step_id=sub_id,
                            kind=StepKind.TASK,
                            task=step.task,
                            recipe=multi_recipe.recipe_id,
                            backend=step.backend,
                            profile=step.profile,
                            inputs=sub_inputs,
                            params=dict(validated_parent_params),
                            options=dict(step.options),
                            reuse_cache=effective_reuse,
                            acceptance=list(step.acceptance) if sub_id in exported_sub_ids else [],
                        )
                        sub_specs.append(sub_step)
                        meta[sub_id] = {
                            "recipe_id": multi_recipe.recipe_id,
                            "recipe_candidates": list(rstep.candidates),
                            "recipe_param_overrides": dict(rstep.param_overrides),
                            "colocate_group": child_cgroup,
                            "from_multi_step_recipe": True,
                            "is_recipe_output": sub_id in exported_sub_ids,
                        }
                    flat.extend(sub_specs)
                    continue

            # Case 3: Atomic step (Model+Op, Single-step Task, or Passthrough ComfyUI Task)
            leaf = step.model_copy(
                deep=True,
                update={
                    "step_id": full_id,
                    "kind": kind,
                    "inputs": rewritten_inputs,
                    "reuse_cache": effective_reuse,
                },
            )
            flat.append(leaf)
            if colocate_group:
                meta[full_id] = {"colocate_group": colocate_group}

        return flat, meta, output_redirects

    def _resolve_multi_step_recipe_if_any(
        self, step: StepSpec, task: TaskManifest | None
    ) -> TaskRecipeManifest | None:
        if task is None or task.mode != "declarative":
            return None
        if step.recipe and step.recipe != "auto":
            rec = task.recipes.get(step.recipe)
            if rec is None or rec.readiness == ReadinessStatus.INVALID:
                raise CastError(
                    ErrorCode.NOT_FOUND,
                    f"Unknown or invalid recipe {step.recipe!r} for task {task.task_id!r}.",
                    step_id=step.step_id,
                )
            return rec if len(rec.steps) > 1 else None
        valid_recipes = [
            r for r in task.recipes.values() if r.readiness != ReadinessStatus.INVALID
        ]
        if len(valid_recipes) == 1 and len(valid_recipes[0].steps) > 1:
            return valid_recipes[0]
        return None

    # ------------------------------------------------------------------
    # Stage 1: Task Contract Validation (No Forced Model Defaults!) & Candidate Filtering
    # ------------------------------------------------------------------

    def _validate_task_contract_if_needed(
        self, step: StepSpec, step_meta: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Validate explicit user params against TaskManifest.params WITHOUT injecting fixed defaults."""
        if (step_meta or {}).get("from_multi_step_recipe"):
            # Parent task contract was already validated once during flattening.
            return dict(step.params)
        if step.resolved_kind() != StepKind.TASK:
            return dict(step.params)
        if not step.task:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Task step {step.step_id!r} requires 'task'.",
                step_id=step.step_id,
            )
        task: TaskManifest | None = self.registry.get_task(step.task)
        if task is None:
            raise CastError(
                ErrorCode.NOT_FOUND,
                f"Unknown task {step.task!r} in step {step.step_id!r}.",
                step_id=step.step_id,
            )

        validated: dict[str, Any] = {}
        for k, v in step.params.items():
            if k in task.params:
                spec = task.params[k]
                if v == "auto":
                    if not spec.get("allow_auto", False):
                        raise CastError(
                            ErrorCode.INVALID_INPUT,
                            f"Parameter {k!r} does not allow 'auto' in task {task.task_id!r}.",
                            step_id=step.step_id,
                        )
                    validated[k] = "auto"
                else:
                    validated[k] = _validate_field_value(k, v, spec, step.step_id)
            else:
                # Allow model-specific extension params to pass through for per-candidate validation
                validated[k] = v

        # Only enforce truly required task inputs (e.g. prompt / workflow_api_json);
        # never stamp fixed defaults over candidate model defaults!
        for k, spec in task.params.items():
            if k in validated:
                continue
            if spec.get("required", False):
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Missing required task parameter {k!r} for task {task.task_id!r}.",
                    step_id=step.step_id,
                )
        return validated

    def _load_direct_artifacts(self, steps: list[StepSpec]) -> dict[str, ArtifactRecord]:
        loaded: dict[str, ArtifactRecord] = {}
        if self.storage is None:
            return loaded
        for step in steps:
            for binding in step.inputs.values():
                aid, _src_step, _src_port = _parse_input_ref(binding)
                if aid is not None and aid not in loaded:
                    art = self.storage.get_artifact(aid)
                    if art is None:
                        raise CastError(
                            ErrorCode.NOT_FOUND,
                            f"Input artifact not found: {aid}",
                            step_id=step.step_id,
                            details={"artifact_id": aid},
                        )
                    loaded[aid] = art
        return loaded

    def _synthesize_comfyui_passthrough_impl(
        self,
        step: StepSpec,
        task: TaskManifest,
    ) -> ImplementationSpec:
        if step.backend and step.backend not in {"auto", "comfyui"}:
            raise CastError(
                ErrorCode.NO_MATCH,
                f"Task {task.task_id!r} only supports backend 'comfyui', got {step.backend!r}.",
                step_id=step.step_id,
            )
        comfy_backend = self.registry.get_backend("comfyui")
        if comfy_backend is None or comfy_backend.readiness == ReadinessStatus.INVALID:
            raise CastError(
                ErrorCode.NO_MATCH,
                "ComfyUI backend is unavailable for comfyui-workflow task.",
                step_id=step.step_id,
            )

        requested_env = step.options.get("env_profile")
        resolved_env_id = (
            str(requested_env)
            if isinstance(requested_env, str) and requested_env and requested_env != "auto"
            else comfy_backend.default_env_profile
        )
        env = self.registry.get_env_profile(resolved_env_id)
        if env is None or env.readiness == ReadinessStatus.INVALID or env.backend_id != "comfyui":
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Unknown or invalid ComfyUI env_profile {resolved_env_id!r}.",
                step_id=step.step_id,
            )

        raw_graph = step.params.get("workflow_api_json")
        if not isinstance(raw_graph, dict):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                "comfyui-workflow requires 'workflow_api_json' to be a JSON object.",
                step_id=step.step_id,
            )
        raw_overrides = step.params.get("node_overrides")
        node_overrides = {} if raw_overrides in (None, "auto") else raw_overrides
        if not isinstance(node_overrides, dict):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                "node_overrides must be a JSON object mapping node_id to fields.",
                step_id=step.step_id,
            )
        raw_in_map = step.params.get("input_node_mapping")
        in_map = {} if raw_in_map in (None, "auto") else raw_in_map
        if not isinstance(in_map, dict):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                "input_node_mapping must be a JSON object.",
                step_id=step.step_id,
            )
        raw_out_map = step.params.get("output_node_mapping")
        out_map_raw = {} if raw_out_map in (None, "auto") else raw_out_map
        if out_map_raw and not isinstance(out_map_raw, dict):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                "output_node_mapping must be a JSON object.",
                step_id=step.step_id,
            )

        req_nodes, req_models, resolved_outputs = _inspect_comfyui_raw_graph(
            raw_graph,
            node_overrides=node_overrides,
            output_node_mapping=out_map_raw,
        )

        # Build dynamic input/output port specs matching caller's inputs and resolved output nodes
        dyn_inputs: dict[str, dict[str, Any]] = {}
        for port_name in step.inputs:
            if port_name not in in_map:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Input port {port_name!r} on comfyui-workflow requires a matching entry in input_node_mapping.",
                    step_id=step.step_id,
                )
            dyn_inputs[port_name] = {"artifact_type": "image", "required": True}

        dyn_outputs: dict[str, dict[str, Any]] = {}
        for port, spec in resolved_outputs.items():
            out_spec: dict[str, Any] = {
                "artifact_type": "image",
                "node_id": str(spec["node_id"]),
                "acceptance_rules": list(task.acceptance_rules),
            }
            if isinstance(spec.get("expected_width"), int):
                out_spec["expected_width"] = spec["expected_width"]
            if isinstance(spec.get("expected_height"), int):
                out_spec["expected_height"] = spec["expected_height"]
            dyn_outputs[port] = out_spec

        template_dict = {
            "graph": copy.deepcopy(raw_graph),
            "required_nodes": req_nodes,
            "required_models": req_models,
            "node_overrides": copy.deepcopy(node_overrides),
            "input_node_mapping": copy.deepcopy(in_map),
            "output_node_mapping": copy.deepcopy(resolved_outputs),
            "param_node_mapping": {},
        }
        cfg_hash = sha256_json(template_dict)

        return ImplementationSpec(
            id="comfyui-workflow@comfyui",
            model_id="comfyui-workflow",
            unit_id="comfyui-workflow@comfyui",
            package_version="1.0.0",
            operation="execute",
            weight_variant=None,
            weight_variants=[],
            tasks=[task.task_id],
            backend="comfyui",
            backend_version="*",
            env_profile=resolved_env_id,
            template=template_dict,
            inputs=dyn_inputs,
            outputs=dyn_outputs,
            params={
                "workflow_api_json": {"type": "object", "required": True, "scope": "request"},
                "node_overrides": {"type": "object", "default": {}, "allow_auto": True, "scope": "request"},
                "input_node_mapping": {"type": "object", "default": {}, "allow_auto": True, "scope": "request"},
                "output_node_mapping": {"type": "object", "default": {}, "allow_auto": True, "scope": "request"},
            },
            options={
                "vram_mode": {
                    "type": "string",
                    "enum": ["default", "lowvram"],
                    "default": "default",
                    "allow_auto": True,
                    "scope": "launch",
                },
                "env_profile": {
                    "type": "string",
                    "default": resolved_env_id,
                    "allow_auto": True,
                    "scope": "launch",
                },
            },
            resource_estimate=None,
            profiles={},
            resolved_env_profile=resolved_env_id,
            env_lock_hash=env.env_lock_hash,
            weight_revision="none",
            weight_files=[],
            config_or_template_hash=cfg_hash,
            readiness=env.readiness,
            missing_resources=list(env.missing_resources),
        )

    def _match_step_selector(
        self,
        step: StepSpec,
        step_meta: dict[str, Any],
        valid_impls: list[ImplementationSpec],
    ) -> list[tuple[ImplementationSpec, str | None]]:
        kind = step.resolved_kind()

        if kind == StepKind.MODEL:
            if not step.model or not step.operation:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Model step {step.step_id!r} requires 'model' and 'operation'.",
                    step_id=step.step_id,
                )
            matched = [
                (i, None)
                for i in valid_impls
                if i.model_id == step.model
                and i.operation == step.operation
                and (not step.unit_id or step.unit_id == "auto" or i.unit_id == step.unit_id)
                and (
                    not step.weight_variant
                    or step.weight_variant == "auto"
                    or i.weight_variant == step.weight_variant
                )
                and (not step.implementation_id or i.id == step.implementation_id)
                and (not step.backend or step.backend == "auto" or i.backend == step.backend)
            ]
            return matched

        if kind == StepKind.TASK:
            task = self.registry.get_task(step.task or "")
            if task is None:
                return []
            if task.mode == "comfyui_passthrough":
                return [(self._synthesize_comfyui_passthrough_impl(step, task), None)]

            # Multi-step recipe leaf: match explicitly bound selectors for that sub-step
            if step_meta.get("from_multi_step_recipe"):
                rec_id = step_meta.get("recipe_id")
                sels: list[RecipeCandidateSelector] = step_meta.get("recipe_candidates") or []
                out: list[tuple[ImplementationSpec, str | None]] = []
                seen: set[tuple[str, str]] = set()
                for sel in sels:
                    for i in valid_impls:
                        if i.model_id != sel.model or i.operation != sel.operation:
                            continue
                        if sel.backend and i.backend != sel.backend:
                            continue
                        if sel.unit_id and i.unit_id != sel.unit_id:
                            continue
                        if sel.weight_variant and i.weight_variant != sel.weight_variant:
                            continue
                        if step.backend and step.backend != "auto" and i.backend != step.backend:
                            continue
                        key = (i.model_id, i.id)
                        if key not in seen:
                            seen.add(key)
                            out.append((i, rec_id))
                return out

            # Standard single-step declarative task recipes
            out = []
            seen = set()
            for recipe in task.recipes.values():
                if recipe.readiness == ReadinessStatus.INVALID or len(recipe.steps) != 1:
                    continue
                if step.recipe and step.recipe != "auto" and recipe.recipe_id != step.recipe:
                    continue
                rstep = recipe.steps[0]
                for sel in rstep.candidates:
                    for i in valid_impls:
                        if i.model_id != sel.model or i.operation != sel.operation:
                            continue
                        if sel.backend and i.backend != sel.backend:
                            continue
                        if sel.unit_id and i.unit_id != sel.unit_id:
                            continue
                        if sel.weight_variant and i.weight_variant != sel.weight_variant:
                            continue
                        if step.model and step.model != "auto" and i.model_id != step.model:
                            continue
                        if step.backend and step.backend != "auto" and i.backend != step.backend:
                            continue
                        if step.unit_id and step.unit_id != "auto" and i.unit_id != step.unit_id:
                            continue
                        if (
                            step.weight_variant
                            and step.weight_variant != "auto"
                            and i.weight_variant != step.weight_variant
                        ):
                            continue
                        if step.implementation_id and i.id != step.implementation_id:
                            continue
                        key = (i.model_id, i.id)
                        if key not in seen:
                            seen.add(key)
                            if rstep.param_overrides:
                                step_meta.setdefault("single_recipe_overrides", {})[key] = dict(
                                    rstep.param_overrides
                                )
                            out.append((i, recipe.recipe_id))
            return out

        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Unsupported step kind {kind!r}.",
            step_id=step.step_id,
        )

    @staticmethod
    def _requested_dimensions(
        *,
        step: StepSpec,
        step_params: dict[str, Any],
        uploaded_artifacts: dict[str, ArtifactRecord],
        propagated_dims: dict[str, dict[str, dict[str, Any]]],
    ) -> dict[str, Any]:
        dims: dict[str, Any] = {}
        for k in ("width", "height", "num_frames"):
            if k in step_params and step_params[k] != "auto":
                dims[k] = step_params[k]
        for binding in step.inputs.values():
            aid, src_step, src_port = _parse_input_ref(binding)
            if aid and aid in uploaded_artifacts:
                meta = uploaded_artifacts[aid].metadata
                for k in ("width", "height", "frame_count"):
                    if k in meta:
                        mapped_k = "num_frames" if k == "frame_count" else k
                        dims.setdefault(mapped_k, meta[k])
            elif src_step and src_port:
                up_dims = (propagated_dims.get(src_step) or {}).get(src_port) or {}
                for k in ("width", "height", "num_frames"):
                    if k in up_dims:
                        dims.setdefault(k, up_dims[k])
        return dims

    @staticmethod
    def _effective_inputs_for_candidate(
        step: StepSpec,
        step_params: dict[str, Any],
        step_meta: dict[str, Any],
        impl: ImplementationSpec,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Scope parent task params/options to what this candidate declares and apply recipe param_overrides."""
        is_multi = bool(step_meta.get("from_multi_step_recipe"))
        recipe_overrides: dict[str, Any] = {}
        if is_multi:
            recipe_overrides = dict(step_meta.get("recipe_param_overrides") or {})
            scoped_params = {k: v for k, v in step_params.items() if k in impl.params}
            scoped_opts = {
                k: v
                for k, v in step.options.items()
                if not str(k).startswith("__") and k in impl.options
            }
        else:
            single_ov = (step_meta.get("single_recipe_overrides") or {}).get((impl.model_id, impl.id))
            if isinstance(single_ov, dict):
                recipe_overrides = dict(single_ov)
            scoped_params = dict(step_params)
            scoped_opts = {k: v for k, v in step.options.items() if not str(k).startswith("__")}

        # Recipe param_overrides act as recipe-level defaults when the caller did not lock the param.
        merged_params = dict(scoped_params)
        for rk, rv in recipe_overrides.items():
            if rk in impl.params and (rk not in merged_params or merged_params[rk] == "auto"):
                merged_params[rk] = rv
        return merged_params, scoped_opts

    def _precheck_explicit_fields_for_candidate(
        self,
        step: StepSpec,
        step_params: dict[str, Any],
        step_meta: dict[str, Any],
        impl: ImplementationSpec,
    ) -> str | None:
        scoped_params, scoped_opts = self._effective_inputs_for_candidate(
            step, step_params, step_meta, impl
        )
        for k, v in scoped_params.items():
            if k not in impl.params:
                return f"Unsupported parameter {k!r} for implementation {impl.id!r}"
            if v == "auto":
                if not impl.params[k].get("allow_auto", False):
                    return f"Parameter {k!r} does not allow 'auto' on {impl.id!r}"
                continue
            try:
                _validate_field_value(k, v, impl.params[k], step.step_id)
            except CastError as exc:
                return exc.message

        for k, v in scoped_opts.items():
            if k not in impl.options:
                return f"Unsupported option {k!r} for implementation {impl.id!r}"
            if v == "auto":
                if not impl.options[k].get("allow_auto", False):
                    return f"Option {k!r} does not allow 'auto' on {impl.id!r}"
                continue
            try:
                _validate_field_value(k, v, impl.options[k], step.step_id)
            except CastError as exc:
                return exc.message
        return None

    def _filter_step_candidates(
        self,
        *,
        step: StepSpec,
        step_params: dict[str, Any],
        step_meta: dict[str, Any],
        workflow: Workflow,
        uploaded_artifacts: dict[str, ArtifactRecord],
        requested_dims: dict[str, Any],
        hardware: HardwareSnapshot,
        target_device: str,
        diagnostics: list[CandidateDiagnostic],
    ) -> list[StepCandidate]:
        valid_impls = self.registry.list_valid_implementations(ready_only=False)
        matched = self._match_step_selector(step, step_meta, valid_impls)
        if not matched:
            raise CastError(
                ErrorCode.NO_MATCH,
                f"No valid registered implementation matches step {step.step_id!r}.",
                step_id=step.step_id,
            )

        candidates: list[StepCandidate] = []
        missing_only_rejections: list[MissingResource] = []
        budget_rejections: list[str] = []
        param_rejections: list[str] = []

        for impl, recipe_id in matched:
            # 0. If step requires colocate: in_process, backend must explicitly support in_process_handoff
            if step_meta.get("colocate_group"):
                b_manifest = self.registry.get_backend(impl.backend)
                if not b_manifest or not bool(b_manifest.capabilities.get("in_process_handoff")):
                    diagnostics.append(
                        CandidateDiagnostic(
                            step_id=step.step_id,
                            model_id=impl.model_id,
                            implementation_id=impl.id,
                            backend_id=impl.backend,
                            status="rejected",
                            reason=f"Backend {impl.backend!r} does not support colocate: in_process handoff.",
                        )
                    )
                    continue

            # 1. Hardware requirements check (backend + unit + weight variant, incl. min_compute_capability)
            hw_err = _check_hardware_requirements(
                self.registry.get_backend(impl.backend),
                hardware,
                target_device,
                impl_reqs=impl.hardware_requirements,
            )
            if hw_err:
                diagnostics.append(
                    CandidateDiagnostic(
                        step_id=step.step_id,
                        model_id=impl.model_id,
                        implementation_id=impl.id,
                        backend_id=impl.backend,
                        status="rejected",
                        reason=hw_err,
                    )
                )
                continue

            # 2. Check input ports exist & required inputs supplied
            port_err = self._check_step_input_ports(step, impl, uploaded_artifacts)
            if port_err:
                diagnostics.append(
                    CandidateDiagnostic(
                        step_id=step.step_id,
                        model_id=impl.model_id,
                        implementation_id=impl.id,
                        backend_id=impl.backend,
                        status="rejected",
                        reason=port_err,
                    )
                )
                continue

            # 3. Pre-filter candidates incompatible with explicit user params/options
            field_err = self._precheck_explicit_fields_for_candidate(step, step_params, step_meta, impl)
            if field_err:
                param_rejections.append(field_err)
                diagnostics.append(
                    CandidateDiagnostic(
                        step_id=step.step_id,
                        model_id=impl.model_id,
                        implementation_id=impl.id,
                        backend_id=impl.backend,
                        status="rejected",
                        reason=field_err,
                    )
                )
                continue

            # 4. Check Quality constraints (e.g., min_scale)
            if workflow.quality.min_scale is not None and "scale" in impl.params:
                scale_spec = impl.params["scale"]
                allowed_scales = scale_spec.get("enum")
                if allowed_scales and max(allowed_scales) < workflow.quality.min_scale:
                    diagnostics.append(
                        CandidateDiagnostic(
                            step_id=step.step_id,
                            model_id=impl.model_id,
                            implementation_id=impl.id,
                            backend_id=impl.backend,
                            status="rejected",
                            reason=f"Max scale {max(allowed_scales)} below quality.min_scale {workflow.quality.min_scale}",
                        )
                    )
                    continue

            # 5. Check readiness / auto_pull gate
            if impl.readiness == ReadinessStatus.AVAILABLE:
                if not workflow.auto_pull:
                    missing_only_rejections.extend(impl.missing_resources)
                    diagnostics.append(
                        CandidateDiagnostic(
                            step_id=step.step_id,
                            model_id=impl.model_id,
                            implementation_id=impl.id,
                            backend_id=impl.backend,
                            status="rejected",
                            reason="Implementation is available but not ready locally (auto_pull=false).",
                        )
                    )
                    continue
                unpullable = [m for m in impl.missing_resources if not m.pullable]
                if unpullable:
                    missing_only_rejections.extend(unpullable)
                    diagnostics.append(
                        CandidateDiagnostic(
                            step_id=step.step_id,
                            model_id=impl.model_id,
                            implementation_id=impl.id,
                            backend_id=impl.backend,
                            status="rejected",
                            reason=f"Missing unpullable resource: {unpullable[0].resource_id}",
                        )
                    )
                    continue

            # 6. Expand eligible profiles consistent with user-locked options & run hardware/budget gates
            requested_profile = None if step.profile in (None, "auto") else step.profile
            profile_names: list[str | None]
            if requested_profile is not None:
                if requested_profile not in impl.profiles:
                    diagnostics.append(
                        CandidateDiagnostic(
                            step_id=step.step_id,
                            model_id=impl.model_id,
                            implementation_id=impl.id,
                            backend_id=impl.backend,
                            status="rejected",
                            reason=f"Requested profile {requested_profile!r} not declared.",
                        )
                    )
                    continue
                profile_names = [requested_profile]
            else:
                profile_names = sorted(impl.profiles.keys()) if impl.profiles else [None]

            _scoped_params, scoped_opts = self._effective_inputs_for_candidate(
                step, step_params, step_meta, impl
            )
            eligible_profiles: list[tuple[str | None, dict[str, Any] | None]] = []
            for prof in profile_names:
                if prof is not None:
                    pcfg = impl.profiles[prof]
                    if _options_conflict_with_profile(scoped_opts, pcfg):
                        if requested_profile is not None:
                            est = _resolve_estimate_for_effective_options(
                                impl, scoped_opts, None
                            )
                            eligible_profiles.append((prof, est))
                        continue
                    est = pcfg.get("resource_estimate") or impl.resource_estimate
                    eligible_profiles.append((prof, est))
                else:
                    est = _resolve_estimate_for_effective_options(impl, scoped_opts, None)
                    eligible_profiles.append((None, est))

            if not eligible_profiles and requested_profile is None:
                est = _resolve_estimate_for_effective_options(impl, scoped_opts, None)
                eligible_profiles.append((None, est))

            any_profile_passed = False
            last_budget_reason = ""
            for prof, est in eligible_profiles:
                cap_est = _conservative_capacity_estimate(impl, scoped_opts, est)
                ok_hw, hw_cap_reason = _check_hardware_capacity_for_estimate(hardware, cap_est)
                if not ok_hw:
                    last_budget_reason = hw_cap_reason
                    continue
                ok, reason = _check_budget_for_estimate(
                    budget=workflow.budget,
                    estimate=est,
                    requested_dims=requested_dims,
                )
                if ok:
                    any_profile_passed = True
                    candidates.append(
                        StepCandidate(
                            step_id=step.step_id,
                            implementation=impl,
                            recipe_id=recipe_id,
                            profile=prof,
                            resource_estimate=est,
                        )
                    )
                else:
                    last_budget_reason = reason

            if any_profile_passed:
                diagnostics.append(
                    CandidateDiagnostic(
                        step_id=step.step_id,
                        model_id=impl.model_id,
                        implementation_id=impl.id,
                        backend_id=impl.backend,
                        status="candidate",
                    )
                )
            else:
                budget_rejections.append(last_budget_reason)
                diagnostics.append(
                    CandidateDiagnostic(
                        step_id=step.step_id,
                        model_id=impl.model_id,
                        implementation_id=impl.id,
                        backend_id=impl.backend,
                        status="rejected",
                        reason=last_budget_reason,
                    )
                )

        if not candidates:
            if budget_rejections:
                raise CastError(
                    ErrorCode.BUDGET_EXCEEDED,
                    f"All candidates for step {step.step_id!r} failed budget pre-check: {budget_rejections[0]}",
                    step_id=step.step_id,
                    details={"reasons": budget_rejections},
                )
            if missing_only_rejections:
                raise CastError(
                    ErrorCode.MISSING_RESOURCE,
                    f"No locally ready candidate for step {step.step_id!r}.",
                    step_id=step.step_id,
                    hint="Run `cast pull` or enable auto_pull=true.",
                    details={
                        "missing_resources": [
                            m.model_dump(mode="json") for m in missing_only_rejections
                        ]
                    },
                )
            if param_rejections:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Explicit parameters/options rejected for step {step.step_id!r}: {param_rejections[0]}",
                    step_id=step.step_id,
                    details={"reasons": param_rejections},
                )
            raise CastError(
                ErrorCode.NO_MATCH,
                f"No candidate satisfied constraints for step {step.step_id!r}.",
                step_id=step.step_id,
            )

        return candidates

    def _check_step_input_ports(
        self,
        step: StepSpec,
        impl: ImplementationSpec,
        uploaded_artifacts: dict[str, ArtifactRecord],
    ) -> str | None:
        for port_name, port_spec in impl.inputs.items():
            if port_spec.get("required", True) and port_name not in step.inputs:
                return f"Missing required input port {port_name!r}"
        for port_name, binding in step.inputs.items():
            if port_name not in impl.inputs:
                return f"Undeclared input port {port_name!r}"
            aid, _, _ = _parse_input_ref(binding)
            if aid is not None and aid in uploaded_artifacts:
                art = uploaded_artifacts[aid]
                dst_type = str(impl.inputs[port_name]["artifact_type"])
                err = _check_port_types_compatible(
                    registry=self.registry,
                    src_type_name=art.artifact_type,
                    dst_type_name=dst_type,
                    src_metadata=art.metadata,
                )
                if err:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Incompatible input artifact on step {step.step_id!r}.{port_name}: {err}",
                        step_id=step.step_id,
                    )
        return None

    # ------------------------------------------------------------------
    # Stage 3: Unified Validation Gate & ExecutionPlan Freezing
    # ------------------------------------------------------------------

    def _validate_and_freeze(
        self,
        *,
        workflow: Workflow,
        ordered_steps: list[StepSpec],
        depends_on: dict[str, list[str]],
        step_candidates: dict[str, list[StepCandidate]],
        step_meta: dict[str, dict[str, Any]],
        root_exports: dict[tuple[str, str], str | dict[str, str]],
        task_validated_params: dict[str, dict[str, Any]],
        proposal: PlanProposal,
        uploaded_artifacts: dict[str, ArtifactRecord],
        hardware: HardwareSnapshot,
        target_device: str,
        diagnostics: list[CandidateDiagnostic],
    ) -> tuple[list[FrozenStep], list[MissingResource]]:
        frozen_steps: list[FrozenStep] = []
        chosen_impl_by_step: dict[str, ImplementationSpec] = {}
        final_output_dims: dict[str, dict[str, dict[str, Any]]] = {}
        missing_by_key: dict[tuple[str, str], MissingResource] = {}
        colocate_group_sig: dict[str, tuple[str, str, str]] = {}

        for step in ordered_steps:
            decision = proposal.decisions.get(step.step_id)
            if decision is None:
                raise CastError(
                    ErrorCode.NO_MATCH,
                    f"Policy did not provide a decision for step {step.step_id!r}.",
                    step_id=step.step_id,
                )

            matched_cand = self._find_authorized_candidate(
                step_candidates[step.step_id], decision
            )
            impl = matched_cand.implementation
            chosen_impl_by_step[step.step_id] = impl

            # Verify backend supports in_process_handoff when colocated
            colocate_group = (step_meta.get(step.step_id) or {}).get("colocate_group")
            if colocate_group:
                b_manifest = self.registry.get_backend(impl.backend)
                if not b_manifest or not bool(b_manifest.capabilities.get("in_process_handoff")):
                    raise CastError(
                        ErrorCode.NO_MATCH,
                        f"Colocated step {step.step_id!r} requires a backend with capabilities.in_process_handoff=true "
                        f"(got {impl.backend!r}).",
                        step_id=step.step_id,
                    )

            # Cross-step port compatibility check against upstream chosen implementations
            for port_name, binding in step.inputs.items():
                _aid, src_step_id, src_port = _parse_input_ref(binding)
                if src_step_id is not None and src_port is not None:
                    up_impl = chosen_impl_by_step[src_step_id]
                    if src_port not in up_impl.outputs:
                        raise CastError(
                            ErrorCode.INVALID_INPUT,
                            f"Step {step.step_id!r} references non-existent port "
                            f"{src_step_id}.{src_port}.",
                            step_id=step.step_id,
                        )
                    src_type = str(up_impl.outputs[src_port]["artifact_type"])
                    dst_type = str(impl.inputs[port_name]["artifact_type"])
                    compat_err = _check_port_types_compatible(
                        registry=self.registry,
                        src_type_name=src_type,
                        dst_type_name=dst_type,
                    )
                    if compat_err:
                        raise CastError(
                            ErrorCode.INVALID_INPUT,
                            f"Port type mismatch between {src_step_id}.{src_port} and "
                            f"{step.step_id}.{port_name}: {compat_err}",
                            step_id=step.step_id,
                        )

            merged_params, merged_options = self._merge_and_validate_fields(
                step=step,
                step_params=task_validated_params[step.step_id],
                step_meta=step_meta.get(step.step_id) or {},
                impl=impl,
                decision=decision,
            )

            final_input_dims = self._requested_dimensions(
                step=step,
                step_params=merged_params,
                uploaded_artifacts=uploaded_artifacts,
                propagated_dims=final_output_dims,
            )
            final_estimate = _resolve_estimate_for_effective_options(
                impl, merged_options, decision.profile
            )
            final_cap_estimate = _conservative_capacity_estimate(impl, merged_options, final_estimate)
            ok_hw_cap, hw_cap_reason = _check_hardware_capacity_for_estimate(
                hardware, final_cap_estimate
            )
            if not ok_hw_cap:
                raise CastError(
                    ErrorCode.BUDGET_EXCEEDED,
                    f"Final configuration for step {step.step_id!r} exceeds hardware capacity: {hw_cap_reason}",
                    step_id=step.step_id,
                )
            ok_budget, budget_reason = _check_budget_for_estimate(
                budget=workflow.budget,
                estimate=final_estimate,
                requested_dims=final_input_dims,
            )
            if not ok_budget:
                raise CastError(
                    ErrorCode.BUDGET_EXCEEDED,
                    f"Final configuration for step {step.step_id!r} violates budget: {budget_reason}",
                    step_id=step.step_id,
                )

            final_output_dims[step.step_id] = _infer_step_output_dims(
                merged_params, final_input_dims
            )

            launch_args: dict[str, Any] = {}
            init_options: dict[str, Any] = {}
            request_params: dict[str, Any] = {}

            for k, v in merged_params.items():
                scope = str((impl.params.get(k) or {}).get("scope", "request"))
                if scope == "launch":
                    launch_args[k] = v
                elif scope == "init":
                    init_options[k] = v
                else:
                    request_params[k] = v

            for k, v in merged_options.items():
                scope = str((impl.options.get(k) or {}).get("scope", "init"))
                if scope == "launch":
                    launch_args[k] = v
                elif scope == "init":
                    init_options[k] = v
                else:
                    request_params[k] = v

            effective_params = {**launch_args, **init_options, **request_params}
            frozen_seed: int | None = None
            if "seed" in effective_params:
                if not isinstance(effective_params["seed"], int) or isinstance(
                    effective_params["seed"], bool
                ):
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Frozen seed for step {step.step_id!r} must be an integer.",
                        step_id=step.step_id,
                    )
                frozen_seed = effective_params["seed"]

            worker_config_hash = sha256_json(
                {
                    "backend_id": impl.backend,
                    "env_profile_id": impl.resolved_env_profile,
                    "env_lock_hash": impl.env_lock_hash,
                    "launch_args": launch_args,
                }
            )
            if colocate_group:
                proc_sig = (impl.backend, impl.resolved_env_profile, worker_config_hash)
                existing_sig = colocate_group_sig.get(colocate_group)
                if existing_sig is None:
                    colocate_group_sig[colocate_group] = proc_sig
                elif existing_sig != proc_sig:
                    raise CastError(
                        ErrorCode.NO_MATCH,
                        f"Colocated steps in group {colocate_group!r} selected incompatible process configurations "
                        f"{existing_sig[:2]!r} (worker_config_hash mismatch).",
                        step_id=step.step_id,
                    )
            instance_fingerprint = sha256_json(
                {
                    "backend_id": impl.backend,
                    "model_id": impl.model_id,
                    "implementation_id": impl.id,
                    "env_lock_hash": impl.env_lock_hash,
                    "weight_revision": impl.weight_revision,
                    "config_or_template_hash": impl.config_or_template_hash,
                    "init_options": init_options,
                }
            )

            bound_resources = self._freeze_bound_resources(impl)
            acceptance_spec = self._freeze_acceptance_spec(step, impl)

            frozen_steps.append(
                FrozenStep(
                    step_id=step.step_id,
                    kind=step.resolved_kind(),
                    depends_on=list(depends_on[step.step_id]),
                    model_id=impl.model_id,
                    package_version=impl.package_version,
                    unit_id=impl.unit_id,
                    implementation_id=impl.id,
                    operation=impl.operation,
                    weight_variant=impl.weight_variant,
                    task=step.task,
                    recipe=matched_cand.recipe_id or step.recipe,
                    colocate_group=colocate_group,
                    backend_id=impl.backend,
                    env_profile_id=impl.resolved_env_profile,
                    env_lock_hash=impl.env_lock_hash,
                    weight_revision=impl.weight_revision,
                    config_or_template_hash=impl.config_or_template_hash,
                    worker_config_hash=worker_config_hash,
                    instance_fingerprint=instance_fingerprint,
                    target_device=target_device,
                    seed=frozen_seed,
                    launch_args=launch_args,
                    init_options=init_options,
                    effective_params=effective_params,
                    param_aliases=dict(impl.param_aliases),
                    bound_resources=bound_resources,
                    inputs=dict(step.inputs),
                    input_specs=dict(impl.inputs),
                    output_specs=dict(impl.outputs),
                    acceptance_spec=acceptance_spec,
                    reuse_cache=step.reuse_cache,
                    resource_estimate=final_estimate,
                )
            )

            for diag in diagnostics:
                if (
                    diag.step_id == step.step_id
                    and diag.model_id == impl.model_id
                    and diag.implementation_id == impl.id
                ):
                    diag.status = "selected"

            for m in impl.missing_resources:
                missing_by_key[(m.resource_type, m.resource_id)] = m

        self._assign_delivery_modes(frozen_steps, root_exports)
        return frozen_steps, list(missing_by_key.values())

    @staticmethod
    def _assign_delivery_modes(
        frozen_steps: list[FrozenStep],
        root_exports: dict[tuple[str, str], str | dict[str, str]],
    ) -> None:
        """Freeze per-port delivery modes: `in_process` inside colocate groups, `artifact` at disk boundaries."""
        by_id = {s.step_id: s for s in frozen_steps}
        exported_leaf_ports: set[tuple[str, str]] = set()
        for binding in root_exports.values():
            _aid, src_sid, src_port = _parse_input_ref(binding)
            if src_sid and src_port:
                exported_leaf_ports.add((src_sid, src_port))

        inproc_consumers: dict[tuple[str, str], int] = {}
        artifact_consumers: dict[tuple[str, str], int] = {}

        for step in frozen_steps:
            in_delivery: dict[str, str] = {}
            for port_name, binding in step.inputs.items():
                aid, src_sid, src_port = _parse_input_ref(binding)
                if aid is not None:
                    in_delivery[port_name] = "artifact"
                    continue
                assert src_sid is not None and src_port is not None
                up_step = by_id.get(src_sid)
                same_colocate = (
                    up_step is not None
                    and bool(step.colocate_group)
                    and step.colocate_group == up_step.colocate_group
                    and step.worker_config_hash == up_step.worker_config_hash
                )
                if same_colocate:
                    in_delivery[port_name] = "in_process"
                    inproc_consumers[(src_sid, src_port)] = inproc_consumers.get((src_sid, src_port), 0) + 1
                else:
                    in_delivery[port_name] = "artifact"
                    artifact_consumers[(src_sid, src_port)] = artifact_consumers.get((src_sid, src_port), 0) + 1
            step.input_delivery = in_delivery  # type: ignore[assignment]

        for step in frozen_steps:
            out_delivery: dict[str, str] = {}
            for port_name in step.output_specs:
                key = (step.step_id, port_name)
                has_inproc = inproc_consumers.get(key, 0) > 0
                has_art = artifact_consumers.get(key, 0) > 0
                is_exported = key in exported_leaf_ports or (not has_inproc and not has_art)
                if has_inproc and (has_art or is_exported):
                    out_delivery[port_name] = "both"
                elif has_inproc:
                    out_delivery[port_name] = "in_process"
                else:
                    out_delivery[port_name] = "artifact"
            step.output_delivery = out_delivery  # type: ignore[assignment]

    @staticmethod
    def _find_authorized_candidate(
        candidates: list[StepCandidate], decision: StepDecision
    ) -> StepCandidate:
        for cand in candidates:
            if (
                cand.implementation.model_id == decision.model_id
                and cand.implementation.id == decision.implementation_id
                and cand.profile == decision.profile
            ):
                return cand
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Policy selected unauthorized candidate ({decision.model_id}, {decision.implementation_id}, "
            f"profile={decision.profile}) for step {decision.step_id!r}.",
            step_id=decision.step_id,
        )

    def _merge_and_validate_fields(
        self,
        *,
        step: StepSpec,
        step_params: dict[str, Any],
        step_meta: dict[str, Any],
        impl: ImplementationSpec,
        decision: StepDecision,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        scoped_params, clean_user_opts = self._effective_inputs_for_candidate(
            step, step_params, step_meta, impl
        )
        explicit_user_params = (
            {k: v for k, v in step.params.items() if k in impl.params}
            if step_meta.get("from_multi_step_recipe")
            else step.params
        )

        self._verify_policy_field_authorization(
            step_id=step.step_id,
            field_kind="parameter",
            schema=impl.params,
            explicit_user_vals=explicit_user_params,
            policy_vals=decision.filled_params,
            impl_id=impl.id,
        )
        self._verify_policy_field_authorization(
            step_id=step.step_id,
            field_kind="option",
            schema=impl.options,
            explicit_user_vals=clean_user_opts,
            policy_vals=decision.filled_options,
            impl_id=impl.id,
        )

        for k in scoped_params:
            if k not in impl.params:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Unsupported parameter {k!r} for implementation {impl.id!r}.",
                    step_id=step.step_id,
                )
        for k in clean_user_opts:
            if k not in impl.options:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Unsupported option {k!r} for implementation {impl.id!r}.",
                    step_id=step.step_id,
                )

        profile_cfg = impl.profiles.get(decision.profile, {}) if decision.profile else {}
        profile_params = profile_cfg.get("params") or {}
        profile_options = profile_cfg.get("options") or {}

        merged_params = self._resolve_schema_map(
            step_id=step.step_id,
            schema=impl.params,
            profile_vals=profile_params,
            policy_vals=decision.filled_params,
            user_vals=scoped_params,
            explicit_user_vals=explicit_user_params,
        )
        merged_options = self._resolve_schema_map(
            step_id=step.step_id,
            schema=impl.options,
            profile_vals=profile_options,
            policy_vals=decision.filled_options,
            user_vals=clean_user_opts,
            explicit_user_vals=clean_user_opts,
        )
        return merged_params, merged_options

    @staticmethod
    def _verify_policy_field_authorization(
        *,
        step_id: str,
        field_kind: str,
        schema: dict[str, dict[str, Any]],
        explicit_user_vals: dict[str, Any],
        policy_vals: dict[str, Any],
        impl_id: str,
    ) -> None:
        """Strictly allow policy fills ONLY for authorized auto fields not explicitly locked by caller."""
        for k, val in policy_vals.items():
            if k not in schema:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Policy injected undeclared {field_kind} {k!r} for implementation {impl_id!r}.",
                    step_id=step_id,
                )
            spec = schema[k]
            user_explicitly_set = k in explicit_user_vals and explicit_user_vals[k] != "auto"
            if user_explicitly_set:
                if val != explicit_user_vals[k]:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Policy attempted to override user-locked {field_kind} {k!r} on step {step_id!r}.",
                        step_id=step_id,
                    )
                continue
            allow_auto = bool(spec.get("allow_auto", False))
            if not allow_auto:
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Policy attempted to inject non-auto {field_kind} {k!r} on step {step_id!r}.",
                    step_id=step_id,
                )

    @staticmethod
    def _resolve_schema_map(
        *,
        step_id: str,
        schema: dict[str, dict[str, Any]],
        profile_vals: dict[str, Any],
        policy_vals: dict[str, Any],
        user_vals: dict[str, Any],
        explicit_user_vals: dict[str, Any],
    ) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        for field_name, spec in schema.items():
            # Precedence: impl default < profile < policy auto-fill < user explicit non-auto
            val: Any = None
            has_val = False
            if "default" in spec and spec["default"] is not None:
                val = spec["default"]
                has_val = True
            if field_name in profile_vals and profile_vals[field_name] is not None:
                val = profile_vals[field_name]
                has_val = True
            if field_name in user_vals and user_vals[field_name] != "auto":
                val = user_vals[field_name]
                has_val = True
            if field_name in policy_vals and policy_vals[field_name] is not None:
                val = policy_vals[field_name]
                has_val = True
            if field_name in explicit_user_vals and explicit_user_vals[field_name] != "auto":
                val = explicit_user_vals[field_name]
                has_val = True

            if not has_val:
                if spec.get("required", False):
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Missing required field {field_name!r} for step {step_id!r}.",
                        step_id=step_id,
                    )
                continue

            resolved[field_name] = _validate_field_value(field_name, val, spec, step_id)
        return resolved

    def _freeze_bound_resources(self, impl: ImplementationSpec) -> dict[str, Any]:
        bound: dict[str, Any] = {
            "weights_dir": str(self.registry.config.weights_dir.resolve()),
            "weight_files": list(impl.weight_files),
            "native_config": dict(impl.native_config),
            "param_aliases": dict(impl.param_aliases),
        }

        if impl.native_config.get("checkpoint_relpath"):
            bound["model_path"] = str(
                (self.registry.config.weights_dir / impl.native_config["checkpoint_relpath"]).resolve()
            )
        elif impl.native_config.get("model_relpath"):
            bound["model_path"] = str(
                (self.registry.config.weights_dir / impl.native_config["model_relpath"]).resolve()
            )
        if impl.native_config.get("config_relpath"):
            bound["config_dir"] = str(
                (self.registry.config.weights_dir / impl.native_config["config_relpath"]).resolve()
            )

        if impl.template:
            tpl = copy.deepcopy(impl.template)
            tpl_rel = tpl.get("path")
            if tpl_rel:
                tpl_path = (impl.package_dir / str(tpl_rel)).resolve()
                bound["template_path"] = str(tpl_path)
                if tpl_path.is_file():
                    bound["template_sha256"] = sha256_bytes(tpl_path.read_bytes())
            elif isinstance(tpl.get("graph"), dict):
                bound["template_json"] = copy.deepcopy(tpl["graph"])
            bound["template"] = tpl

        return bound

    def _freeze_acceptance_spec(self, step: StepSpec, impl: ImplementationSpec) -> dict[str, Any]:
        rules: list[str] = []
        if step.task:
            task = self.registry.get_task(step.task)
            if task:
                rules.extend(task.acceptance_rules)
        for port_spec in impl.outputs.values():
            for r in port_spec.get("acceptance_rules", []):
                if r not in rules:
                    rules.append(r)
        for r in step.acceptance:
            if r not in rules:
                rules.append(r)
        return {
            "rules": rules,
            "outputs": {
                port: {
                    "artifact_type": spec["artifact_type"],
                    "acceptance_rules": list(spec.get("acceptance_rules", [])),
                }
                for port, spec in impl.outputs.items()
            },
        }
