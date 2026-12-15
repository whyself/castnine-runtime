"""Declarative capability registry and locked resource puller."""

from cast_runtime.registry.puller import ResourcePuller, file_lock
from cast_runtime.registry.registry import CapabilityRegistry
from cast_runtime.registry.schemas import (
    ArtifactTypeDef,
    BackendManifest,
    EnvProfileManifest,
    ImplementationSpec,
    ModelPackageManifest,
    ModelUnitManifest,
    RecipeCandidateSelector,
    RecipeStepSpec,
    TaskManifest,
    TaskRecipeManifest,
    UnitWeightVariantConfig,
    WeightFileSpec,
    WeightsManifest,
    WeightVariantSpec,
)

__all__ = [
    "ArtifactTypeDef",
    "BackendManifest",
    "CapabilityRegistry",
    "EnvProfileManifest",
    "ImplementationSpec",
    "ModelPackageManifest",
    "ModelUnitManifest",
    "RecipeCandidateSelector",
    "RecipeStepSpec",
    "ResourcePuller",
    "TaskManifest",
    "TaskRecipeManifest",
    "UnitWeightVariantConfig",
    "WeightFileSpec",
    "WeightVariantSpec",
    "WeightsManifest",
    "file_lock",
]
