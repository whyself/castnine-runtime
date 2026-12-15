"""Demo deterministic static-rule PlanningPolicy implementation."""

from __future__ import annotations

import random
from typing import Any, Callable

from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import ReadOnlyContextSnapshot, StepSpec, Workflow
from cast_runtime.planner.policy import PlanProposal, StepCandidate, StepDecision
from cast_runtime.registry.schemas import ImplementationSpec

SeedGenerator = Callable[[], int]


def _default_seed_generator() -> int:
    return random.SystemRandom().randint(0, 2**31 - 1)


def _reference_resolution_pixels(cand: StepCandidate) -> int:
    est = cand.resource_estimate or cand.implementation.resource_estimate or {}
    ref = est.get("reference_input") if isinstance(est, dict) else None
    if not isinstance(ref, dict):
        return 0
    w = ref.get("width")
    h = ref.get("height")
    if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
        return int(w) * int(h)
    return 0


def _candidate_sort_key(cand: StepCandidate) -> tuple[int, int, str, str, str]:
    # Demo static heuristic: among hardware/budget-eligible candidates, prefer higher native
    # reference resolution first, then baseline profile, then deterministic lexicographical order.
    return (
        -_reference_resolution_pixels(cand),
        0 if cand.profile in (None, "baseline") else 1,
        cand.implementation.model_id,
        cand.implementation.id,
        cand.profile or "",
    )


def _is_ports_compatible(
    step: StepSpec,
    impl: ImplementationSpec,
    chosen_impls: dict[str, ImplementationSpec],
) -> bool:
    for port_name, binding in step.inputs.items():
        if not isinstance(binding, dict) or "from" not in binding:
            continue
        raw = binding["from"]
        if not isinstance(raw, str) or "." not in raw:
            continue
        src_step_id, src_port = raw.split(".", 1)
        up_impl = chosen_impls.get(src_step_id)
        if up_impl is None:
            continue
        if src_port not in up_impl.outputs or port_name not in impl.inputs:
            return False
        src_type = up_impl.outputs[src_port].get("artifact_type")
        dst_type = impl.inputs[port_name].get("artifact_type")
        if src_type != dst_type:
            return False
    return True


class StaticPlanningPolicy:
    """Data-driven deterministic static baseline policy.

    - Never hardcodes specific model or backend names.
    - Orders candidates deterministically by capacity-eligible native capability and lexicographical key.
    - Respects colocate_group (same backend + env_profile across colocated steps).
    - Selects the first whole-graph port-compatible combination and deterministically resolves
      authorized `auto` parameters/options within each implementation's declared whitelist.
    """

    name: str = "static_rule_v1"

    def __init__(self, *, seed_generator: SeedGenerator | None = None) -> None:
        self._seed_generator = seed_generator or _default_seed_generator

    def select(
        self,
        *,
        workflow: Workflow,
        step_candidates: dict[str, list[StepCandidate]],
        context: ReadOnlyContextSnapshot,
    ) -> PlanProposal:
        ordered_cands: dict[str, list[StepCandidate]] = {}
        for step in workflow.steps:
            cands = step_candidates.get(step.step_id, [])
            if not cands:
                raise CastError(
                    ErrorCode.NO_MATCH,
                    f"No eligible candidates available for step {step.step_id!r}.",
                    step_id=step.step_id,
                )
            ordered_cands[step.step_id] = sorted(cands, key=_candidate_sort_key)

        chosen_combo: dict[str, StepCandidate] = {}
        chosen_impls: dict[str, ImplementationSpec] = {}
        colocate_env_by_group: dict[str, tuple[str, str]] = {}

        def _backtrack(idx: int) -> bool:
            if idx == len(workflow.steps):
                return True
            step = workflow.steps[idx]
            cgroup = step.options.get("__colocate_group") if isinstance(step.options, dict) else None
            for cand in ordered_cands[step.step_id]:
                if not _is_ports_compatible(step, cand.implementation, chosen_impls):
                    continue
                env_sig = (cand.implementation.backend, cand.implementation.resolved_env_profile)
                added_group = False
                if cgroup:
                    existing = colocate_env_by_group.get(str(cgroup))
                    if existing is not None and existing != env_sig:
                        continue
                    if existing is None:
                        colocate_env_by_group[str(cgroup)] = env_sig
                        added_group = True
                chosen_combo[step.step_id] = cand
                chosen_impls[step.step_id] = cand.implementation
                if _backtrack(idx + 1):
                    return True
                del chosen_combo[step.step_id]
                del chosen_impls[step.step_id]
                if added_group and cgroup:
                    del colocate_env_by_group[str(cgroup)]
            return False

        if not _backtrack(0):
            for step in workflow.steps:
                chosen_combo[step.step_id] = ordered_cands[step.step_id][0]

        decisions: dict[str, StepDecision] = {}
        for step in workflow.steps:
            chosen = chosen_combo[step.step_id]
            impl = chosen.implementation
            filled_params = self._fill_auto_fields(
                schema=impl.params,
                user_values=dict(step.params),
                profile_values=(impl.profiles.get(chosen.profile, {}).get("params") or {})
                if chosen.profile
                else {},
            )
            user_opts = {k: v for k, v in step.options.items() if not str(k).startswith("__")}
            filled_options = self._fill_auto_fields(
                schema=impl.options,
                user_values=user_opts,
                profile_values=(impl.profiles.get(chosen.profile, {}).get("options") or {})
                if chosen.profile
                else {},
            )
            decisions[step.step_id] = StepDecision(
                step_id=step.step_id,
                model_id=impl.model_id,
                implementation_id=impl.id,
                profile=chosen.profile,
                filled_params=filled_params,
                filled_options=filled_options,
            )

        return PlanProposal(
            decisions=decisions,
            rationale="Selected first deterministic port-compatible combination by static capacity-eligible capability order.",
        )

    def _fill_auto_fields(
        self,
        *,
        schema: dict[str, dict[str, Any]],
        user_values: dict[str, Any],
        profile_values: dict[str, Any],
    ) -> dict[str, Any]:
        filled: dict[str, Any] = {}
        for field_name, spec in schema.items():
            user_val = user_values.get(field_name)
            has_explicit = field_name in user_values and user_val != "auto"
            if has_explicit:
                continue

            prof_val = profile_values.get(field_name)
            default_val = spec.get("default")
            allow_auto = bool(spec.get("allow_auto", False))
            needs_auto = user_val == "auto" or (
                field_name not in user_values and (prof_val == "auto" or default_val == "auto")
            )
            if not allow_auto and not needs_auto:
                continue

            if field_name == "seed" and (
                needs_auto or (field_name not in user_values and default_val is None and allow_auto)
            ):
                filled[field_name] = int(self._seed_generator())
                continue

            if needs_auto and allow_auto:
                if prof_val is not None and prof_val != "auto":
                    filled[field_name] = prof_val
                elif default_val is not None and default_val != "auto":
                    filled[field_name] = default_val
                elif "enum" in spec and spec["enum"]:
                    filled[field_name] = spec["enum"][0]
                elif "min" in spec:
                    filled[field_name] = spec["min"]
                elif spec.get("type") == "boolean":
                    filled[field_name] = False
        return filled
