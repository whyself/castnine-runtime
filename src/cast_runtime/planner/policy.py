"""Pluggable PlanningPolicy protocol and strategy DTOs (strictly decoupled from Planner core)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from cast_runtime.models import ReadOnlyContextSnapshot, Workflow
from cast_runtime.registry.schemas import ImplementationSpec


class StepCandidate(BaseModel):
    """A single valid, pre-filtered candidate for a workflow step."""

    step_id: str
    implementation: ImplementationSpec
    recipe_id: str | None = None
    profile: str | None = None
    resource_estimate: dict[str, Any] | None = None


class StepDecision(BaseModel):
    """Policy choice for a single step: selected implementation, optional profile, and auto fills."""

    step_id: str
    model_id: str
    implementation_id: str
    profile: str | None = None
    filled_params: dict[str, Any] = Field(default_factory=dict)
    filled_options: dict[str, Any] = Field(default_factory=dict)


class PlanProposal(BaseModel):
    """Whole-graph proposal emitted by a PlanningPolicy before Planner's unified validation gate."""

    decisions: dict[str, StepDecision]
    rationale: str = ""


@runtime_checkable
class PlanningPolicy(Protocol):
    """Pluggable strategy interface for filling authorized `auto` decisions during planning.

    Static rules, search/optimization algorithms, and LLM/Agent policies all implement this
    single protocol without modifying Planner's candidate filtering or validation gate.
    """

    name: str

    def select(
        self,
        *,
        workflow: Workflow,
        step_candidates: dict[str, list[StepCandidate]],
        context: ReadOnlyContextSnapshot,
    ) -> PlanProposal:
        ...
