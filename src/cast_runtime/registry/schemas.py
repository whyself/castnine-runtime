"""Typed manifest schemas for Cast Runtime declarative registry entities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from cast_runtime.models import ArtifactKind, MissingResource, ReadinessStatus


class ArtifactTypeDef(BaseModel):
    artifact_type: str
    kind: ArtifactKind
    allowed_extensions: list[str] = Field(default_factory=list)
    required_metadata: list[str] = Field(default_factory=list)
    compatibility_keys: list[str] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)


class EnvProfileManifest(BaseModel):
    schema_version: int = 1
    env_profile_id: str
    backend_id: str
    engine_version: str | None = None
    python_version: str
    pyproject_toml: str = "pyproject.toml"
    uv_lock: str = "uv.lock"
    engine_source: dict[str, Any] | None = None
    plugins: list[dict[str, Any]] = Field(default_factory=list)
    shared_weights_mount: dict[str, Any] = Field(default_factory=dict)

    # Computed metadata (populated by registry loader)
    dir_path: Path = Field(default_factory=Path)
    env_lock_hash: str = ""
    readiness: ReadinessStatus = ReadinessStatus.AVAILABLE
    invalid_reason: str | None = None
    missing_resources: list[MissingResource] = Field(default_factory=list)


class BackendManifest(BaseModel):
    schema_version: int = 1
    backend_id: str
    adapter: str
    engine_version: str
    default_env_profile: str
    hardware_requirements: dict[str, Any] = Field(default_factory=dict)
    tools: dict[str, Any] | list[dict[str, Any]] = Field(default_factory=dict)
    capabilities: dict[str, Any] = Field(default_factory=dict)

    # Computed metadata
    dir_path: Path = Field(default_factory=Path)
    readiness: ReadinessStatus = ReadinessStatus.AVAILABLE
    invalid_reason: str | None = None
    missing_resources: list[MissingResource] = Field(default_factory=list)

    def tool_names(self) -> set[str]:
        if isinstance(self.tools, dict):
            return set(self.tools.keys())
        return {str(t.get("name")) for t in self.tools if isinstance(t, dict) and t.get("name")}


class WeightFileSpec(BaseModel):
    role: str | None = None
    remote_path: str
    target_path: str
    sha256: str | None = None
    size_bytes: int | None = None


class WeightVariantSpec(BaseModel):
    source: dict[str, Any]
    revision: str
    root_dir: str | None = None
    hardware_requirements: dict[str, Any] = Field(default_factory=dict)
    files: list[WeightFileSpec] = Field(default_factory=list)


class WeightsManifest(BaseModel):
    schema_version: int = 1
    model_id: str
    package_version: str = "1.0.0"
    description: str = ""
    variants: dict[str, WeightVariantSpec] = Field(default_factory=dict)


class UnitWeightVariantConfig(BaseModel):
    weight_variants: list[str] = Field(default_factory=list)
    resource_estimate: dict[str, Any] | None = None
    profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    param_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    node_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    backend_binding_overrides: dict[str, Any] = Field(default_factory=dict)
    hardware_requirements: dict[str, Any] = Field(default_factory=dict)


class ModelUnitManifest(BaseModel):
    """Single Model x Engine black-box file (<engine>-<workflow>.yaml) for one operation."""

    schema_version: int = 1
    model_id: str
    unit_id: str
    operation: str
    backend: str
    backend_version: str
    env_profile: str | None = None
    hardware_requirements: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    outputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    backend_binding: dict[str, Any] = Field(default_factory=dict)
    template: dict[str, Any] = Field(default_factory=dict)
    weight_variants: dict[str, UnitWeightVariantConfig] = Field(default_factory=dict)
    resource_estimate: dict[str, Any] | None = None
    profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # Computed
    file_path: Path = Field(default_factory=Path)


class ImplementationSpec(BaseModel):
    """Normalized atomic Model x Engine x WeightVariant candidate expanded by CapabilityRegistry."""

    id: str  # "<unit_id>:<weight_variant>" (or "<unit_id>" when weightless)
    model_id: str
    unit_id: str
    package_version: str
    operation: str
    weight_variant: str | None = None
    weight_variants: list[str] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    recipes: list[str] = Field(default_factory=list)
    backend: str
    backend_version: str
    env_profile: str | None = None
    native_config: dict[str, Any] = Field(default_factory=dict)
    param_aliases: dict[str, str] = Field(default_factory=dict)
    template: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    outputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    resource_estimate: dict[str, Any] | None = None
    profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    hardware_requirements: dict[str, Any] = Field(default_factory=dict)

    # Resolved / computed by CapabilityRegistry
    resolved_env_profile: str = ""
    env_lock_hash: str = ""
    weight_revision: str = "none"
    weight_files: list[dict[str, Any]] = Field(default_factory=list)
    config_or_template_hash: str = ""
    package_dir: Path = Field(default_factory=Path)
    readiness: ReadinessStatus = ReadinessStatus.INVALID
    invalid_reason: str | None = None
    missing_resources: list[MissingResource] = Field(default_factory=list)

    @property
    def sort_key(self) -> tuple[str, str]:
        return (self.model_id, self.id)


class ModelPackageManifest(BaseModel):
    schema_version: int = 1
    model_id: str
    package_version: str
    description: str = ""
    weights: dict[str, WeightVariantSpec] = Field(default_factory=dict)
    units: list[ModelUnitManifest] = Field(default_factory=list)
    implementations: list[ImplementationSpec] = Field(default_factory=list)

    # Computed
    dir_path: Path = Field(default_factory=Path)
    readiness: ReadinessStatus = ReadinessStatus.INVALID
    invalid_reason: str | None = None


class RecipeCandidateSelector(BaseModel):
    model: str
    operation: str
    backend: str | None = None
    unit_id: str | None = None
    weight_variant: str | None = None


class RecipeStepSpec(BaseModel):
    step_id: str
    inputs: dict[str, str | dict[str, str]] = Field(default_factory=dict)
    candidates: list[RecipeCandidateSelector] = Field(default_factory=list)
    param_overrides: dict[str, Any] = Field(default_factory=dict)


class TaskRecipeManifest(BaseModel):
    schema_version: int = 1
    recipe_id: str
    task: str
    description: str = ""
    colocate: Literal["none", "in_process"] = "none"
    steps: list[RecipeStepSpec] = Field(default_factory=list)
    outputs: dict[str, dict[str, str]] = Field(default_factory=dict)

    # Computed
    file_path: Path = Field(default_factory=Path)
    readiness: ReadinessStatus = ReadinessStatus.INVALID
    invalid_reason: str | None = None


class TaskManifest(BaseModel):
    schema_version: int = 1
    task_id: str
    mode: Literal["declarative", "comfyui_passthrough"] = "declarative"
    description: str = ""
    inputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    outputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    acceptance_rules: list[str] = Field(default_factory=list)

    # Computed metadata
    dir_path: Path = Field(default_factory=Path)
    file_path: Path = Field(default_factory=Path)
    recipes: dict[str, TaskRecipeManifest] = Field(default_factory=dict)
    readiness: ReadinessStatus = ReadinessStatus.READY
    invalid_reason: str | None = None
