"""Declarative capability registry with 3-state readiness (ready / available / invalid)."""

from __future__ import annotations

import copy
import json
import re
import threading
from pathlib import Path
from typing import Any

import yaml

from cast_runtime.config import RuntimeConfig
from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import (
    FrozenStep,
    MissingResource,
    ReadinessStatus,
    sha256_bytes,
    sha256_file,
    sha256_json,
)
from cast_runtime.registry.schemas import (
    ArtifactTypeDef,
    BackendManifest,
    EnvProfileManifest,
    ImplementationSpec,
    ModelPackageManifest,
    ModelUnitManifest,
    RecipeCandidateSelector,
    TaskManifest,
    TaskRecipeManifest,
    UnitWeightVariantConfig,
    WeightVariantSpec,
    WeightsManifest,
)

_FLOATING_REVISIONS: frozenset[str] = frozenset({"main", "master", "head", "latest", ""})
_SPEC_TOKEN_RE = re.compile(r"^\s*(>=|<=|==|!=|~=|>|<)?\s*([^\s,]+)\s*$")


def _parse_semver(version: str) -> tuple[int, ...] | None:
    cleaned = version.strip().lstrip("vV")
    if not cleaned:
        return None
    parts = cleaned.split(".")
    nums: list[int] = []
    for part in parts:
        m = re.match(r"^(\d+)", part)
        if not m:
            return None
        nums.append(int(m.group(1)))
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def _version_matches_spec(engine_version: str, spec: str) -> bool:
    """Lightweight PEP-440-style version range check without heavy dependencies."""
    spec_str = (spec or "").strip()
    if not spec_str or spec_str == "*":
        return True
    eng_raw = (engine_version or "").strip()
    eng_ver = _parse_semver(eng_raw)

    for clause in spec_str.split(","):
        clause = clause.strip()
        if not clause:
            continue
        m = _SPEC_TOKEN_RE.match(clause)
        if not m:
            return False
        op = m.group(1) or "=="
        target_raw = m.group(2)
        target_ver = _parse_semver(target_raw)
        if eng_ver is None or target_ver is None:
            if op == "==":
                if eng_raw != target_raw:
                    return False
            elif op == "!=":
                if eng_raw == target_raw:
                    return False
            else:
                return False
            continue

        if op == ">=" and not (eng_ver >= target_ver):
            return False
        if op == "<=" and not (eng_ver <= target_ver):
            return False
        if op == ">" and not (eng_ver > target_ver):
            return False
        if op == "<" and not (eng_ver < target_ver):
            return False
        if op == "==" and not (eng_ver == target_ver):
            return False
        if op == "!=" and not (eng_ver != target_ver):
            return False
        if op == "~=":
            if eng_ver < target_ver:
                return False
            if eng_ver[0] != target_ver[0]:
                return False
    return True


def _load_yaml_file(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _is_pullable_source(source: dict[str, Any]) -> tuple[bool, str]:
    stype = str(source.get("type", "")).strip()
    if stype == "huggingface":
        if source.get("repo_id"):
            return True, ""
        return False, "Hugging Face source missing repo_id"
    if stype == "direct_url":
        if source.get("url"):
            return True, ""
        return False, "direct_url source missing url"
    return False, f"Unsupported weight source type: {stype!r}"


def _validate_weight_variant(variant_id: str, variant: WeightVariantSpec) -> str | None:
    rev = (variant.revision or "").strip()
    if rev.lower() in _FLOATING_REVISIONS:
        return f"Weight variant {variant_id!r} uses floating or empty revision {variant.revision!r}"
    stype = str(variant.source.get("type", "")).strip()
    for wf in variant.files:
        if not wf.target_path or ".." in Path(wf.target_path).parts:
            return f"Weight variant {variant_id!r} has invalid target_path {wf.target_path!r}"
        if stype == "direct_url" and not wf.sha256:
            return f"Weight variant {variant_id!r} direct_url file {wf.remote_path!r} must declare sha256"
    return None


def _compute_env_lock_hash(env_dir: Path, raw_env: dict[str, Any]) -> str:
    pyproject_path = env_dir / str(raw_env.get("pyproject_toml", "pyproject.toml"))
    uv_lock_path = env_dir / str(raw_env.get("uv_lock", "uv.lock"))
    payload: dict[str, Any] = {
        "env_profile_id": raw_env.get("env_profile_id"),
        "backend_id": raw_env.get("backend_id"),
        "python_version": raw_env.get("python_version"),
        "engine_source": raw_env.get("engine_source"),
        "plugins": raw_env.get("plugins") or [],
        "shared_weights_mount": raw_env.get("shared_weights_mount") or {},
        "pyproject_sha256": sha256_file(pyproject_path) if pyproject_path.is_file() else None,
        "uv_lock_sha256": sha256_file(uv_lock_path) if uv_lock_path.is_file() else None,
    }
    if raw_env.get("engine_version") is not None:
        payload["engine_version"] = raw_env.get("engine_version")
    return sha256_json(payload)


def _compute_config_or_template_hash(
    *,
    package_dir: Path,
    native_config: dict[str, Any],
    param_aliases: dict[str, str],
    template: dict[str, Any],
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    params: dict[str, Any],
) -> tuple[str, str | None]:
    """Hash native config or template JSON content PLUS all execution-affecting mappings."""
    template_bytes_hash: str | None = None
    tpl_rel = template.get("path")
    if tpl_rel:
        tpl_path = (package_dir / str(tpl_rel)).resolve()
        if not tpl_path.is_file():
            return "", f"Template file not found: {tpl_rel}"
        template_bytes_hash = sha256_bytes(tpl_path.read_bytes())
    elif isinstance(template.get("graph"), dict):
        template_bytes_hash = sha256_json(template["graph"])

    payload = {
        "native_config": native_config,
        "param_aliases": param_aliases,
        "template_sha256": template_bytes_hash,
        "template_mappings": {
            "required_nodes": template.get("required_nodes", []),
            "required_models": template.get("required_models", {}),
            "node_overrides": template.get("node_overrides", {}),
            "input_node_mapping": template.get("input_node_mapping", {}),
            "output_node_mapping": template.get("output_node_mapping", {}),
            "param_node_mapping": template.get("param_node_mapping", {}),
        },
        "inputs": inputs,
        "outputs": outputs,
        "params": params,
    }
    return sha256_json(payload), None


def _rel_model_name_for_folder(target_path: str, folder: str | None) -> str:
    norm = target_path.replace("\\", "/").lstrip("/")
    if folder:
        prefix = folder.strip("/") + "/"
        if norm.startswith(prefix):
            return norm[len(prefix) :]
    return Path(norm).name


class CapabilityRegistry:
    """Read-only declarative capability index built from registry/ and backends/."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self.artifact_types: dict[str, ArtifactTypeDef] = {}
        self.env_profiles: dict[str, EnvProfileManifest] = {}
        self.backends: dict[str, BackendManifest] = {}
        self.models: dict[str, ModelPackageManifest] = {}
        self.tasks: dict[str, TaskManifest] = {}
        self._implementations: dict[tuple[str, str], ImplementationSpec] = {}
        self.reload()

    def reload(self) -> None:
        with self._lock:
            artifact_types = self._load_artifact_types()
            env_profiles = self._load_env_profiles()
            backends = self._load_backends(env_profiles)
            models = self._load_models(artifact_types, env_profiles, backends)

            impls: dict[tuple[str, str], ImplementationSpec] = {}
            for pkg in models.values():
                for impl in pkg.implementations:
                    impls[(impl.model_id, impl.id)] = impl

            tasks = self._load_tasks(artifact_types, backends, impls)

            self.artifact_types = artifact_types
            self.env_profiles = env_profiles
            self.backends = backends
            self.models = models
            self.tasks = tasks
            self._implementations = impls

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def _load_artifact_types(self) -> dict[str, ArtifactTypeDef]:
        result: dict[str, ArtifactTypeDef] = {}
        root = self.config.artifact_types_dir
        if not root.is_dir():
            return result
        for path in sorted(root.rglob("*.yaml")):
            raw = _load_yaml_file(path) or {}
            if not isinstance(raw, dict):
                continue
            entries = raw.get("artifact_types")
            if isinstance(entries, dict):
                for key, spec in entries.items():
                    data = dict(spec or {})
                    data.setdefault("artifact_type", key)
                    item = ArtifactTypeDef.model_validate(data)
                    if item.artifact_type in result:
                        raise CastError(
                            ErrorCode.INVALID_INPUT,
                            f"Duplicate artifact_type {item.artifact_type!r} declared in {path}",
                        )
                    result[item.artifact_type] = item
            elif "artifact_type" in raw:
                item = ArtifactTypeDef.model_validate(raw)
                if item.artifact_type in result:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Duplicate artifact_type {item.artifact_type!r} declared in {path}",
                    )
                result[item.artifact_type] = item
        return result

    def _check_env_profile_ready(
        self, env: EnvProfileManifest
    ) -> tuple[ReadinessStatus, list[MissingResource]]:
        missing: list[MissingResource] = []
        env_root = self.config.envs_dir / env.env_profile_id
        marker = env_root / ".ready.json"
        env_ready = False
        if marker.is_file():
            try:
                meta = json.loads(marker.read_text(encoding="utf-8"))
                py_exe = Path(meta.get("python_executable", ""))
                if meta.get("env_lock_hash") == env.env_lock_hash and py_exe.is_file():
                    env_ready = True
                    if env.engine_source:
                        eng_dir = Path(meta.get("engine_dir", ""))
                        if not eng_dir.is_dir():
                            env_ready = False
            except Exception:
                env_ready = False

        if not env_ready:
            pyproject_path = env.dir_path / env.pyproject_toml
            pullable = pyproject_path.is_file()
            missing.append(
                MissingResource(
                    resource_type="env_profile",
                    resource_id=env.env_profile_id,
                    env_profile_id=env.env_profile_id,
                    target_path=str(env_root),
                    pullable=pullable,
                    reason=(
                        f"Isolated environment {env.env_profile_id!r} is not built or out of date."
                        if pullable
                        else f"Missing {env.pyproject_toml} in {env.dir_path}"
                    ),
                    source={
                        "template_dir": str(env.dir_path),
                        "python_version": env.python_version,
                        "engine_source": env.engine_source,
                        "plugins": env.plugins,
                    },
                )
            )
            return ReadinessStatus.AVAILABLE, missing
        return ReadinessStatus.READY, []

    def _load_env_profiles(self) -> dict[str, EnvProfileManifest]:
        result: dict[str, EnvProfileManifest] = {}
        root = self.config.env_templates_dir
        if not root.is_dir():
            return result
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            env_yaml = child / "env.yaml"
            if not env_yaml.is_file():
                continue
            try:
                raw = _load_yaml_file(env_yaml) or {}
                env = EnvProfileManifest.model_validate(raw)
                env.dir_path = child.resolve()
                if env.env_profile_id != child.name:
                    env.readiness = ReadinessStatus.INVALID
                    env.invalid_reason = (
                        f"env_profile_id {env.env_profile_id!r} must match directory name {child.name!r}"
                    )
                elif not (child / env.pyproject_toml).is_file():
                    env.readiness = ReadinessStatus.INVALID
                    env.invalid_reason = f"Missing {env.pyproject_toml} in {child}"
                elif not (child / env.uv_lock).is_file():
                    env.readiness = ReadinessStatus.INVALID
                    env.invalid_reason = f"Missing locked dependency file {env.uv_lock} in {child}"
                else:
                    invalid_ref = None
                    if env.engine_source:
                        ref = str(env.engine_source.get("ref", "")).strip()
                        if ref.lower() in _FLOATING_REVISIONS:
                            invalid_ref = f"engine_source.ref must be pinned, got {ref!r}"
                    for plug in env.plugins:
                        pref = str(plug.get("ref", "")).strip()
                        if pref.lower() in _FLOATING_REVISIONS:
                            invalid_ref = f"plugin ref must be pinned, got {pref!r}"
                    if invalid_ref:
                        env.readiness = ReadinessStatus.INVALID
                        env.invalid_reason = invalid_ref
                    else:
                        env.env_lock_hash = _compute_env_lock_hash(child, raw)
                        env.readiness, env.missing_resources = self._check_env_profile_ready(env)
                result[env.env_profile_id] = env
            except Exception as exc:
                result[child.name] = EnvProfileManifest(
                    env_profile_id=child.name,
                    backend_id="unknown",
                    python_version="",
                    dir_path=child.resolve(),
                    readiness=ReadinessStatus.INVALID,
                    invalid_reason=f"Failed to parse env.yaml: {exc}",
                )
        return result

    def _load_backends(
        self, env_profiles: dict[str, EnvProfileManifest]
    ) -> dict[str, BackendManifest]:
        result: dict[str, BackendManifest] = {}
        root = self.config.backends_dir
        if not root.is_dir():
            return result
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            byaml = child / "backend.yaml"
            if not byaml.is_file():
                continue
            try:
                raw = _load_yaml_file(byaml) or {}
                backend = BackendManifest.model_validate(raw)
                backend.dir_path = child.resolve()
                if backend.backend_id != child.name:
                    backend.readiness = ReadinessStatus.INVALID
                    backend.invalid_reason = (
                        f"backend_id {backend.backend_id!r} must match directory name {child.name!r}"
                    )
                else:
                    default_env = env_profiles.get(backend.default_env_profile)
                    if default_env is None:
                        backend.readiness = ReadinessStatus.INVALID
                        backend.invalid_reason = (
                            f"Unknown default_env_profile {backend.default_env_profile!r}"
                        )
                    elif default_env.readiness == ReadinessStatus.INVALID:
                        backend.readiness = ReadinessStatus.INVALID
                        backend.invalid_reason = (
                            f"Invalid default_env_profile {backend.default_env_profile!r}: {default_env.invalid_reason}"
                        )
                    else:
                        backend.readiness = default_env.readiness
                        backend.missing_resources = list(default_env.missing_resources)
                result[backend.backend_id] = backend
            except Exception as exc:
                result[child.name] = BackendManifest(
                    backend_id=child.name,
                    adapter="",
                    engine_version="",
                    default_env_profile="",
                    dir_path=child.resolve(),
                    readiness=ReadinessStatus.INVALID,
                    invalid_reason=f"Failed to parse backend.yaml: {exc}",
                )
        return result

    def _validate_ports(
        self, ports: dict[str, dict[str, Any]], artifact_types: dict[str, ArtifactTypeDef]
    ) -> str | None:
        for port_name, spec in ports.items():
            atype = spec.get("artifact_type")
            if not atype or atype not in artifact_types:
                return f"Port {port_name!r} references unknown artifact_type {atype!r}"
        return None

    def _check_weight_files(
        self, variants: list[tuple[str, WeightVariantSpec]]
    ) -> tuple[list[dict[str, Any]], list[MissingResource]]:
        files_meta: list[dict[str, Any]] = []
        missing: list[MissingResource] = []
        for variant_id, variant in variants:
            pullable, pull_reason = _is_pullable_source(variant.source)
            for wf in variant.files:
                local_path = (self.config.weights_dir / wf.target_path).resolve()
                files_meta.append(
                    {
                        "variant_id": variant_id,
                        "role": wf.role,
                        "remote_path": wf.remote_path,
                        "target_path": wf.target_path,
                        "local_path": str(local_path),
                        "sha256": wf.sha256,
                        "size_bytes": wf.size_bytes,
                        "revision": variant.revision,
                        "source": variant.source,
                    }
                )
                if not local_path.is_file():
                    missing.append(
                        MissingResource(
                            resource_type="weight_file",
                            resource_id=wf.target_path,
                            target_path=wf.target_path,
                            pullable=pullable,
                            reason=(
                                f"Weight file {wf.target_path!r} not present in shared cache."
                                if pullable
                                else f"Weight file {wf.target_path!r} missing and not pullable: {pull_reason}"
                            ),
                            source={
                                "source": variant.source,
                                "revision": variant.revision,
                                "remote_path": wf.remote_path,
                                "target_path": wf.target_path,
                                "sha256": wf.sha256,
                                "size_bytes": wf.size_bytes,
                            },
                        )
                    )
        return files_meta, missing

    def _load_models(
        self,
        artifact_types: dict[str, ArtifactTypeDef],
        env_profiles: dict[str, EnvProfileManifest],
        backends: dict[str, BackendManifest],
    ) -> dict[str, ModelPackageManifest]:
        """Load registry/models/<model_id>/{weights.yaml, <engine>-<workflow>.yaml}."""
        result: dict[str, ModelPackageManifest] = {}
        root = self.config.models_dir
        if not root.is_dir():
            return result

        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            weights_path = child / "weights.yaml"
            unit_files = sorted(
                p for p in child.glob("*.yaml") if p.name != "weights.yaml"
            )
            if not weights_path.is_file() and not unit_files:
                continue
            try:
                if not weights_path.is_file():
                    raise ValueError(f"Missing required weights.yaml in {child}")
                w_raw = _load_yaml_file(weights_path) or {}
                w_manifest = WeightsManifest.model_validate(w_raw)

                model_id = w_manifest.model_id
                pkg_version = w_manifest.package_version
                pkg_invalid: str | None = None
                if model_id != child.name:
                    pkg_invalid = f"model_id {model_id!r} must match directory name {child.name!r}"
                elif not unit_files:
                    pkg_invalid = f"Model directory {child.name!r} has no engine unit YAML files"

                units: list[ModelUnitManifest] = []
                impl_list: list[ImplementationSpec] = []
                seen_unit_ids: set[str] = set()

                for ufile in unit_files:
                    try:
                        uraw = _load_yaml_file(ufile) or {}
                        unit = ModelUnitManifest.model_validate(uraw)
                        unit.file_path = ufile.resolve()
                        units.append(unit)
                        unit_invalid = pkg_invalid
                        if unit_invalid is None:
                            if unit.model_id != model_id:
                                unit_invalid = (
                                    f"Unit {ufile.name!r} model_id {unit.model_id!r} != {model_id!r}"
                                )
                            elif unit.unit_id in seen_unit_ids:
                                unit_invalid = f"Duplicate unit_id {unit.unit_id!r}"
                            else:
                                seen_unit_ids.add(unit.unit_id)
                                unit_invalid = self._validate_ports(
                                    unit.inputs, artifact_types
                                ) or self._validate_ports(unit.outputs, artifact_types)

                        expanded = self._expand_unit_implementations(
                            unit=unit,
                            package_dir=child.resolve(),
                            package_version=pkg_version,
                            weights=w_manifest.variants,
                            unit_invalid=unit_invalid,
                            env_profiles=env_profiles,
                            backends=backends,
                        )
                        impl_list.extend(expanded)
                    except Exception as uexc:
                        impl_list.append(
                            ImplementationSpec(
                                id=f"{child.name}@{ufile.stem}",
                                model_id=model_id or child.name,
                                unit_id=f"{child.name}@{ufile.stem}",
                                package_version=pkg_version,
                                operation="unknown",
                                backend="unknown",
                                backend_version="",
                                package_dir=child.resolve(),
                                readiness=ReadinessStatus.INVALID,
                                invalid_reason=f"Failed to parse {ufile.name}: {uexc}",
                            )
                        )

                if pkg_invalid:
                    pkg_readiness = ReadinessStatus.INVALID
                elif any(i.readiness == ReadinessStatus.READY for i in impl_list):
                    pkg_readiness = ReadinessStatus.READY
                elif any(i.readiness == ReadinessStatus.AVAILABLE for i in impl_list):
                    pkg_readiness = ReadinessStatus.AVAILABLE
                else:
                    pkg_readiness = ReadinessStatus.INVALID
                    pkg_invalid = "; ".join(
                        f"{i.id}: {i.invalid_reason}" for i in impl_list if i.invalid_reason
                    )

                result[model_id or child.name] = ModelPackageManifest(
                    schema_version=w_manifest.schema_version,
                    model_id=model_id or child.name,
                    package_version=pkg_version,
                    description=w_manifest.description,
                    weights=w_manifest.variants,
                    units=units,
                    implementations=impl_list,
                    dir_path=child.resolve(),
                    readiness=pkg_readiness,
                    invalid_reason=pkg_invalid,
                )
            except Exception as exc:
                result[child.name] = ModelPackageManifest(
                    model_id=child.name,
                    package_version="0.0.0",
                    dir_path=child.resolve(),
                    readiness=ReadinessStatus.INVALID,
                    invalid_reason=f"Failed to parse model package {child.name!r}: {exc}",
                )
        return result

    def _expand_unit_implementations(
        self,
        *,
        unit: ModelUnitManifest,
        package_dir: Path,
        package_version: str,
        weights: dict[str, WeightVariantSpec],
        unit_invalid: str | None,
        env_profiles: dict[str, EnvProfileManifest],
        backends: dict[str, BackendManifest],
    ) -> list[ImplementationSpec]:
        """Expand one ModelUnitManifest across its declared weight_variants into normalized specs."""
        entries: list[tuple[str | None, UnitWeightVariantConfig]] = []
        if unit.weight_variants:
            for vkey, vcfg in unit.weight_variants.items():
                entries.append((vkey, vcfg))
        else:
            entries.append(
                (
                    None,
                    UnitWeightVariantConfig(
                        resource_estimate=unit.resource_estimate,
                        profiles=copy.deepcopy(unit.profiles),
                    ),
                )
            )

        out: list[ImplementationSpec] = []
        for vkey, vcfg in entries:
            impl_id = f"{unit.unit_id}:{vkey}" if vkey else unit.unit_id
            # Support single variant key or multi-weight composition via vcfg.weight_variants
            ref_variants = list(vcfg.weight_variants) if vcfg.weight_variants else ([vkey] if vkey else [])

            merged_params = copy.deepcopy(unit.params)
            for pname, pobj in vcfg.param_overrides.items():
                if pname in merged_params and isinstance(pobj, dict):
                    merged_params[pname] = {**merged_params[pname], **pobj}
                else:
                    merged_params[pname] = dict(pobj)

            binding = copy.deepcopy(unit.backend_binding)
            if vcfg.backend_binding_overrides:
                binding.update(vcfg.backend_binding_overrides)
            param_aliases = {
                str(k): str(v) for k, v in (binding.pop("param_aliases", None) or {}).items()
            }

            template = copy.deepcopy(unit.template)
            if vcfg.node_overrides:
                existing_ov = dict(template.get("node_overrides") or {})
                for nid, fields in vcfg.node_overrides.items():
                    existing_ov[str(nid)] = {**dict(existing_ov.get(str(nid)) or {}), **dict(fields)}
                template["node_overrides"] = existing_ov

            hw_reqs = dict(unit.hardware_requirements)
            hw_reqs.update(vcfg.hardware_requirements)

            impl = ImplementationSpec(
                id=impl_id,
                model_id=unit.model_id,
                unit_id=unit.unit_id,
                package_version=package_version,
                operation=unit.operation,
                weight_variant=vkey,
                weight_variants=ref_variants,
                backend=unit.backend,
                backend_version=unit.backend_version,
                env_profile=unit.env_profile,
                native_config=binding,
                param_aliases=param_aliases,
                template=template,
                inputs=copy.deepcopy(unit.inputs),
                outputs=copy.deepcopy(unit.outputs),
                params=merged_params,
                options=copy.deepcopy(unit.options),
                resource_estimate=vcfg.resource_estimate or unit.resource_estimate,
                profiles=copy.deepcopy(vcfg.profiles or unit.profiles),
                hardware_requirements=hw_reqs,
                package_dir=package_dir,
            )

            self._normalize_impl(
                impl=impl,
                unit_invalid=unit_invalid,
                weights=weights,
                env_profiles=env_profiles,
                backends=backends,
            )
            out.append(impl)
        return out

    def _normalize_impl(
        self,
        *,
        impl: ImplementationSpec,
        unit_invalid: str | None,
        weights: dict[str, WeightVariantSpec],
        env_profiles: dict[str, EnvProfileManifest],
        backends: dict[str, BackendManifest],
    ) -> None:
        if unit_invalid:
            impl.readiness = ReadinessStatus.INVALID
            impl.invalid_reason = unit_invalid
            return

        backend = backends.get(impl.backend)
        if backend is None:
            impl.readiness = ReadinessStatus.INVALID
            impl.invalid_reason = f"Unknown backend {impl.backend!r}"
            return
        if backend.readiness == ReadinessStatus.INVALID:
            impl.readiness = ReadinessStatus.INVALID
            impl.invalid_reason = f"Backend {impl.backend!r} is invalid: {backend.invalid_reason}"
            return

        resolved_env_id = impl.env_profile or backend.default_env_profile
        env = env_profiles.get(resolved_env_id)
        if env is None:
            impl.readiness = ReadinessStatus.INVALID
            impl.invalid_reason = f"Unknown env_profile {resolved_env_id!r}"
            return
        if env.readiness == ReadinessStatus.INVALID:
            impl.readiness = ReadinessStatus.INVALID
            impl.invalid_reason = f"Env profile {resolved_env_id!r} is invalid: {env.invalid_reason}"
            return
        if env.backend_id != impl.backend:
            impl.readiness = ReadinessStatus.INVALID
            impl.invalid_reason = (
                f"Env profile {resolved_env_id!r} belongs to backend {env.backend_id!r}, not {impl.backend!r}"
            )
            return

        effective_engine_version = env.engine_version or backend.engine_version
        if not _version_matches_spec(effective_engine_version, impl.backend_version):
            impl.readiness = ReadinessStatus.INVALID
            impl.invalid_reason = (
                f"Backend {impl.backend!r} (env {resolved_env_id!r}) engine_version "
                f"{effective_engine_version!r} does not satisfy required range {impl.backend_version!r}"
            )
            return

        # Validate referenced weight variants, merge hardware requirements, and resolve role bindings
        variants_to_check: list[tuple[str, WeightVariantSpec]] = []
        files_by_role: dict[str, Any] = {}
        first_root_dir: str | None = None

        for vid in impl.weight_variants:
            if vid not in weights:
                impl.readiness = ReadinessStatus.INVALID
                impl.invalid_reason = f"Unknown weight_variant {vid!r}"
                return
            wspec = weights[vid]
            werr = _validate_weight_variant(vid, wspec)
            if werr:
                impl.readiness = ReadinessStatus.INVALID
                impl.invalid_reason = werr
                return
            variants_to_check.append((vid, wspec))
            if wspec.root_dir and first_root_dir is None:
                first_root_dir = wspec.root_dir
            for k, v in wspec.hardware_requirements.items():
                impl.hardware_requirements.setdefault(k, v)
            for wf in wspec.files:
                if wf.role:
                    files_by_role[wf.role] = wf

        if not variants_to_check:
            impl.weight_revision = "none"
        elif len(variants_to_check) == 1:
            impl.weight_revision = variants_to_check[0][1].revision
        else:
            impl.weight_revision = sha256_json(
                {vid: w.revision for vid, w in variants_to_check}
            )[:16]

        # Auto-resolve Diffusers model_relpath / checkpoint_relpath from weights.yaml
        if impl.backend == "diffusers" and impl.native_config:
            load_mode = str(impl.native_config.get("load_mode") or "").lower()
            if load_mode == "pretrained" and not impl.native_config.get("model_relpath"):
                if first_root_dir:
                    impl.native_config["model_relpath"] = first_root_dir
            elif load_mode == "single_file" and not impl.native_config.get("checkpoint_relpath"):
                ckpt_role = str(impl.native_config.get("checkpoint_role") or "checkpoint")
                wf_match = files_by_role.get(ckpt_role)
                if wf_match is not None:
                    impl.native_config["checkpoint_relpath"] = wf_match.target_path

        # Auto-resolve ComfyUI node_overrides and required_models from weight_role_mapping
        role_map = impl.template.get("weight_role_mapping")
        if isinstance(role_map, dict) and role_map:
            node_overrides: dict[str, dict[str, Any]] = copy.deepcopy(
                impl.template.get("node_overrides") or {}
            )
            req_models: dict[str, list[str]] = copy.deepcopy(
                impl.template.get("required_models") or {}
            )
            for role_name, spec in role_map.items():
                if not isinstance(spec, dict):
                    continue
                wf_match = files_by_role.get(role_name)
                if wf_match is None:
                    impl.readiness = ReadinessStatus.INVALID
                    impl.invalid_reason = (
                        f"Weight variant(s) {impl.weight_variants!r} missing required file role {role_name!r}"
                    )
                    return
                folder = str(spec.get("folder") or "").strip()
                model_name = _rel_model_name_for_folder(wf_match.target_path, folder or None)
                node_id = str(spec.get("node_id") or "")
                field = str(spec.get("field") or "")
                if node_id and field:
                    node_overrides.setdefault(node_id, {})[field] = model_name
                if folder:
                    flist = req_models.setdefault(folder, [])
                    if model_name not in flist:
                        flist.append(model_name)
            impl.template["node_overrides"] = node_overrides
            impl.template["required_models"] = req_models

        cfg_hash, hash_err = _compute_config_or_template_hash(
            package_dir=impl.package_dir,
            native_config=impl.native_config,
            param_aliases=impl.param_aliases,
            template=impl.template,
            inputs=impl.inputs,
            outputs=impl.outputs,
            params=impl.params,
        )
        if hash_err:
            impl.readiness = ReadinessStatus.INVALID
            impl.invalid_reason = hash_err
            return

        impl.resolved_env_profile = resolved_env_id
        impl.env_lock_hash = env.env_lock_hash
        impl.config_or_template_hash = cfg_hash

        w_files, w_missing = self._check_weight_files(variants_to_check)
        impl.weight_files = w_files
        missing = list(env.missing_resources) + w_missing
        impl.missing_resources = missing
        impl.readiness = ReadinessStatus.READY if not missing else ReadinessStatus.AVAILABLE

    def _match_recipe_selector(
        self,
        sel: RecipeCandidateSelector,
        impls: dict[tuple[str, str], ImplementationSpec],
    ) -> list[ImplementationSpec]:
        matched: list[ImplementationSpec] = []
        for impl in impls.values():
            if impl.readiness == ReadinessStatus.INVALID:
                continue
            if impl.model_id != sel.model or impl.operation != sel.operation:
                continue
            if sel.backend and impl.backend != sel.backend:
                continue
            if sel.unit_id and impl.unit_id != sel.unit_id:
                continue
            if sel.weight_variant and impl.weight_variant != sel.weight_variant:
                continue
            matched.append(impl)
        matched.sort(key=lambda i: i.sort_key)
        return matched

    def _compute_recipe_readiness(
        self,
        recipe: TaskRecipeManifest,
        impls: dict[tuple[str, str], ImplementationSpec],
    ) -> tuple[ReadinessStatus, str | None, list[ImplementationSpec]]:
        if not recipe.steps:
            return ReadinessStatus.INVALID, "Recipe must declare at least one step", []

        all_step_impls: list[list[ImplementationSpec]] = []
        referenced: list[ImplementationSpec] = []
        for rstep in recipe.steps:
            step_cands: list[ImplementationSpec] = []
            seen_ids: set[tuple[str, str]] = set()
            for sel in rstep.candidates:
                for impl in self._match_recipe_selector(sel, impls):
                    key = (impl.model_id, impl.id)
                    if key not in seen_ids:
                        seen_ids.add(key)
                        step_cands.append(impl)
                        referenced.append(impl)
            if not step_cands:
                return (
                    ReadinessStatus.INVALID,
                    f"Recipe step {rstep.step_id!r} matched no valid model implementations",
                    [],
                )
            all_step_impls.append(step_cands)

        if all(any(c.readiness == ReadinessStatus.READY for c in cands) for cands in all_step_impls):
            return ReadinessStatus.READY, None, referenced
        return ReadinessStatus.AVAILABLE, None, referenced

    def _load_tasks(
        self,
        artifact_types: dict[str, ArtifactTypeDef],
        backends: dict[str, BackendManifest],
        impls: dict[tuple[str, str], ImplementationSpec],
    ) -> dict[str, TaskManifest]:
        """Load registry/tasks/<task_slug>/{task.yaml, recipes/*.yaml}."""
        result: dict[str, TaskManifest] = {}
        root = self.config.tasks_dir
        if not root.is_dir():
            return result

        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            tpath = child / "task.yaml"
            if not tpath.is_file():
                continue
            try:
                raw = _load_yaml_file(tpath) or {}
                task = TaskManifest.model_validate(raw)
                task.dir_path = child.resolve()
                task.file_path = tpath.resolve()

                err = self._validate_ports(task.inputs, artifact_types) or self._validate_ports(
                    task.outputs, artifact_types
                )
                if err:
                    task.readiness = ReadinessStatus.INVALID
                    task.invalid_reason = err
                elif task.task_id in result:
                    task.readiness = ReadinessStatus.INVALID
                    task.invalid_reason = f"Duplicate task_id {task.task_id!r}"
                elif task.mode == "comfyui_passthrough":
                    comfy = backends.get("comfyui")
                    if comfy is None or comfy.readiness == ReadinessStatus.INVALID:
                        task.readiness = ReadinessStatus.INVALID
                        task.invalid_reason = "ComfyUI backend is missing or invalid"
                    else:
                        task.readiness = comfy.readiness
                else:
                    recipes_dir = child / "recipes"
                    if recipes_dir.is_dir():
                        for rpath in sorted(recipes_dir.glob("*.yaml")):
                            try:
                                rraw = _load_yaml_file(rpath) or {}
                                recipe = TaskRecipeManifest.model_validate(rraw)
                                recipe.file_path = rpath.resolve()
                                if recipe.task != task.task_id:
                                    recipe.readiness = ReadinessStatus.INVALID
                                    recipe.invalid_reason = (
                                        f"Recipe task {recipe.task!r} != {task.task_id!r}"
                                    )
                                else:
                                    rstatus, rerr, ref_impls = self._compute_recipe_readiness(
                                        recipe, impls
                                    )
                                    recipe.readiness = rstatus
                                    recipe.invalid_reason = rerr
                                    if rstatus != ReadinessStatus.INVALID:
                                        for ref in ref_impls:
                                            if task.task_id not in ref.tasks:
                                                ref.tasks.append(task.task_id)
                                            rec_tag = f"{task.task_id}:{recipe.recipe_id}"
                                            if rec_tag not in ref.recipes:
                                                ref.recipes.append(rec_tag)
                                task.recipes[recipe.recipe_id] = recipe
                            except Exception as rexc:
                                task.recipes[rpath.stem] = TaskRecipeManifest(
                                    recipe_id=rpath.stem,
                                    task=task.task_id,
                                    file_path=rpath.resolve(),
                                    readiness=ReadinessStatus.INVALID,
                                    invalid_reason=f"Failed to parse recipe {rpath.name}: {rexc}",
                                )

                    valid_recipes = [
                        r for r in task.recipes.values() if r.readiness != ReadinessStatus.INVALID
                    ]
                    if any(r.readiness == ReadinessStatus.READY for r in valid_recipes):
                        task.readiness = ReadinessStatus.READY
                    elif valid_recipes:
                        task.readiness = ReadinessStatus.AVAILABLE
                    else:
                        task.readiness = ReadinessStatus.AVAILABLE

                result[task.task_id] = task
            except Exception as exc:
                result[child.name] = TaskManifest(
                    task_id=child.name,
                    dir_path=child.resolve(),
                    file_path=tpath.resolve(),
                    readiness=ReadinessStatus.INVALID,
                    invalid_reason=f"Failed to parse task.yaml: {exc}",
                )
        return result

    # ------------------------------------------------------------------
    # Query & Verification APIs
    # ------------------------------------------------------------------

    def get_artifact_type(self, artifact_type: str) -> ArtifactTypeDef | None:
        with self._lock:
            return self.artifact_types.get(artifact_type)

    def list_artifact_types(self) -> list[ArtifactTypeDef]:
        with self._lock:
            return list(self.artifact_types.values())

    def get_env_profile(self, env_profile_id: str) -> EnvProfileManifest | None:
        with self._lock:
            return self.env_profiles.get(env_profile_id)

    def list_env_profiles(self) -> list[EnvProfileManifest]:
        with self._lock:
            return list(self.env_profiles.values())

    def get_backend(self, backend_id: str) -> BackendManifest | None:
        with self._lock:
            return self.backends.get(backend_id)

    def list_backends(self) -> list[BackendManifest]:
        with self._lock:
            return list(self.backends.values())

    def get_task(self, task_id: str) -> TaskManifest | None:
        with self._lock:
            return self.tasks.get(task_id)

    def list_tasks(
        self, *, ready_only: bool = False, include_invalid: bool = False
    ) -> list[TaskManifest]:
        with self._lock:
            out: list[TaskManifest] = []
            for t in self.tasks.values():
                if not include_invalid and t.readiness == ReadinessStatus.INVALID:
                    continue
                if ready_only and t.readiness != ReadinessStatus.READY:
                    continue
                out.append(t)
            return out

    def get_recipe(self, task_id: str, recipe_id: str) -> TaskRecipeManifest | None:
        with self._lock:
            t = self.tasks.get(task_id)
            if t is None:
                return None
            return t.recipes.get(recipe_id)

    def get_model(self, model_id: str) -> ModelPackageManifest | None:
        with self._lock:
            return self.models.get(model_id)

    def list_models(
        self, *, ready_only: bool = False, include_invalid: bool = False
    ) -> list[ModelPackageManifest]:
        with self._lock:
            out: list[ModelPackageManifest] = []
            for pkg in self.models.values():
                if not include_invalid and pkg.readiness == ReadinessStatus.INVALID:
                    continue
                if ready_only and pkg.readiness != ReadinessStatus.READY:
                    continue
                out.append(pkg)
            return out

    def get_implementation(self, model_id: str, implementation_id: str) -> ImplementationSpec | None:
        with self._lock:
            return self._implementations.get((model_id, implementation_id))

    def list_valid_implementations(self, *, ready_only: bool = False) -> list[ImplementationSpec]:
        """Return all valid (ready + available) implementations sorted deterministically by (model_id, id)."""
        with self._lock:
            out = [
                impl
                for impl in self._implementations.values()
                if impl.readiness != ReadinessStatus.INVALID
                and (not ready_only or impl.readiness == ReadinessStatus.READY)
            ]
            out.sort(key=lambda i: i.sort_key)
            return out

    def refresh_readiness(self) -> None:
        """Lightweight disk rescan updating env/weight readiness without re-parsing YAML manifests."""
        with self._lock:
            for env in self.env_profiles.values():
                if env.readiness == ReadinessStatus.INVALID:
                    continue
                env.readiness, env.missing_resources = self._check_env_profile_ready(env)

            for backend in self.backends.values():
                if backend.readiness == ReadinessStatus.INVALID:
                    continue
                default_env = self.env_profiles.get(backend.default_env_profile)
                if default_env is not None and default_env.readiness != ReadinessStatus.INVALID:
                    backend.readiness = default_env.readiness
                    backend.missing_resources = list(default_env.missing_resources)

            for impl in self._implementations.values():
                if impl.readiness == ReadinessStatus.INVALID:
                    continue
                env = self.env_profiles.get(impl.resolved_env_profile)
                env_missing = list(env.missing_resources) if env else []
                w_missing: list[MissingResource] = []
                for wf in impl.weight_files:
                    local_path = Path(wf["local_path"])
                    if not local_path.is_file():
                        pullable, pull_reason = _is_pullable_source(wf.get("source") or {})
                        target_rel = wf["target_path"]
                        w_missing.append(
                            MissingResource(
                                resource_type="weight_file",
                                resource_id=target_rel,
                                target_path=target_rel,
                                pullable=pullable,
                                reason=(
                                    f"Weight file {target_rel!r} not present in shared cache."
                                    if pullable
                                    else f"Weight file {target_rel!r} missing and not pullable: {pull_reason}"
                                ),
                                source={
                                    "source": wf.get("source") or {},
                                    "revision": wf.get("revision"),
                                    "remote_path": wf.get("remote_path"),
                                    "target_path": target_rel,
                                    "sha256": wf.get("sha256"),
                                    "size_bytes": wf.get("size_bytes"),
                                },
                            )
                        )
                impl.missing_resources = env_missing + w_missing
                impl.readiness = (
                    ReadinessStatus.READY if not impl.missing_resources else ReadinessStatus.AVAILABLE
                )

            for pkg in self.models.values():
                if pkg.readiness == ReadinessStatus.INVALID:
                    continue
                if any(i.readiness == ReadinessStatus.READY for i in pkg.implementations):
                    pkg.readiness = ReadinessStatus.READY
                elif any(i.readiness == ReadinessStatus.AVAILABLE for i in pkg.implementations):
                    pkg.readiness = ReadinessStatus.AVAILABLE

            for task in self.tasks.values():
                if task.readiness == ReadinessStatus.INVALID:
                    continue
                if task.mode == "comfyui_passthrough":
                    comfy = self.backends.get("comfyui")
                    if comfy is not None and comfy.readiness != ReadinessStatus.INVALID:
                        task.readiness = comfy.readiness
                    continue
                for recipe in task.recipes.values():
                    if recipe.readiness == ReadinessStatus.INVALID:
                        continue
                    rstatus, _, _ = self._compute_recipe_readiness(recipe, self._implementations)
                    recipe.readiness = rstatus
                valid_recipes = [
                    r for r in task.recipes.values() if r.readiness != ReadinessStatus.INVALID
                ]
                if any(r.readiness == ReadinessStatus.READY for r in valid_recipes):
                    task.readiness = ReadinessStatus.READY
                elif valid_recipes:
                    task.readiness = ReadinessStatus.AVAILABLE

    def verify_frozen_step_resources(self, step: FrozenStep) -> tuple[bool, list[str]]:
        """Verify frozen resources exist and match frozen digests before execution."""
        reasons: list[str] = []

        env_root = self.config.envs_dir / step.env_profile_id
        marker = env_root / ".ready.json"
        if not marker.is_file():
            reasons.append(f"Isolated environment {step.env_profile_id!r} is not ready")
        else:
            try:
                meta = json.loads(marker.read_text(encoding="utf-8"))
                if meta.get("env_lock_hash") != step.env_lock_hash:
                    reasons.append(
                        f"Environment {step.env_profile_id!r} lock hash mismatch "
                        f"(expected {step.env_lock_hash}, found {meta.get('env_lock_hash')})"
                    )
                py_exe = Path(meta.get("python_executable", ""))
                if not py_exe.is_file():
                    reasons.append(f"Environment python executable missing: {py_exe}")
            except Exception as exc:
                reasons.append(f"Corrupt environment marker for {step.env_profile_id!r}: {exc}")

        for wf in step.bound_resources.get("weight_files", []):
            lpath = Path(wf["local_path"])
            if not lpath.is_file():
                reasons.append(f"Frozen weight file missing: {wf.get('target_path', lpath)}")
            elif wf.get("size_bytes") is not None:
                expected_size = int(wf["size_bytes"])
                actual_size = lpath.stat().st_size
                if actual_size != expected_size:
                    reasons.append(
                        f"Frozen weight file size mismatch for {wf.get('target_path', lpath)}: "
                        f"expected {expected_size} bytes, got {actual_size}"
                    )

        tpl_path = step.bound_resources.get("template_path")
        tpl_sha = step.bound_resources.get("template_sha256")
        if tpl_path:
            p = Path(tpl_path)
            if not p.is_file():
                reasons.append(f"Frozen template file missing: {tpl_path}")
            elif tpl_sha and sha256_bytes(p.read_bytes()) != tpl_sha:
                reasons.append(f"Frozen template file content changed: {tpl_path}")

        return (len(reasons) == 0), reasons

    def build_summary(self) -> dict[str, Any]:
        """Build read-only snapshot summary excluding invalid entries (for Planner & API)."""
        with self._lock:
            valid_impls = self.list_valid_implementations()
            return {
                "backends": {
                    bid: {
                        "backend_id": b.backend_id,
                        "engine_version": b.engine_version,
                        "default_env_profile": b.default_env_profile,
                        "readiness": b.readiness.value,
                        "tools": sorted(b.tool_names()),
                        "capabilities": b.capabilities,
                    }
                    for bid, b in self.backends.items()
                    if b.readiness != ReadinessStatus.INVALID
                },
                "tasks": {
                    tid: {
                        "task_id": t.task_id,
                        "mode": t.mode,
                        "inputs": t.inputs,
                        "outputs": t.outputs,
                        "params": t.params,
                        "acceptance_rules": t.acceptance_rules,
                        "readiness": t.readiness.value,
                        "recipes": [
                            {
                                "recipe_id": r.recipe_id,
                                "colocate": r.colocate,
                                "readiness": r.readiness.value,
                                "steps": [s.step_id for s in r.steps],
                            }
                            for r in t.recipes.values()
                            if r.readiness != ReadinessStatus.INVALID
                        ],
                    }
                    for tid, t in self.tasks.items()
                    if t.readiness != ReadinessStatus.INVALID
                },
                "implementations": [
                    {
                        "model_id": i.model_id,
                        "unit_id": i.unit_id,
                        "implementation_id": i.id,
                        "package_version": i.package_version,
                        "operation": i.operation,
                        "weight_variant": i.weight_variant,
                        "tasks": i.tasks,
                        "recipes": i.recipes,
                        "backend_id": i.backend,
                        "env_profile_id": i.resolved_env_profile,
                        "readiness": i.readiness.value,
                        "missing_resources": [m.model_dump(mode="json") for m in i.missing_resources],
                    }
                    for i in valid_impls
                ],
            }

    def resolve_pull_targets(
        self,
        target: str,
        *,
        backend: str | None = None,
        variant: str | None = None,
        include_ready: bool = False,
    ) -> list[MissingResource]:
        """Resolve a model_id, task_id, backend_id, or env_profile_id into deduplicated resources."""
        with self._lock:
            resources: list[MissingResource] = []
            found = False

            def _env_to_res(env_id: str) -> list[MissingResource]:
                env = self.env_profiles.get(env_id)
                if env is None:
                    return []
                if not include_ready:
                    return list(env.missing_resources)
                return [
                    MissingResource(
                        resource_type="env_profile",
                        resource_id=env.env_profile_id,
                        env_profile_id=env.env_profile_id,
                        target_path=str(self.config.envs_dir / env.env_profile_id),
                        pullable=(env.dir_path / env.pyproject_toml).is_file()
                        and (env.dir_path / env.uv_lock).is_file(),
                        reason="",
                        source={
                            "template_dir": str(env.dir_path),
                            "python_version": env.python_version,
                            "engine_source": env.engine_source,
                            "plugins": env.plugins,
                        },
                    )
                ]

            def _impl_to_res(impl: ImplementationSpec) -> list[MissingResource]:
                if not include_ready:
                    return list(impl.missing_resources)
                out = _env_to_res(impl.resolved_env_profile)
                for wf in impl.weight_files:
                    pullable, _ = _is_pullable_source(wf.get("source") or {})
                    out.append(
                        MissingResource(
                            resource_type="weight_file",
                            resource_id=wf["target_path"],
                            target_path=wf["target_path"],
                            pullable=pullable,
                            reason="",
                            source={
                                "source": wf.get("source") or {},
                                "revision": wf.get("revision"),
                                "remote_path": wf.get("remote_path"),
                                "target_path": wf["target_path"],
                                "sha256": wf.get("sha256"),
                                "size_bytes": wf.get("size_bytes"),
                            },
                        )
                    )
                return out

            if target in self.models:
                found = True
                pkg = self.models[target]
                if pkg.readiness == ReadinessStatus.INVALID:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Model package {target!r} is invalid: {pkg.invalid_reason}",
                    )
                matched_any = False
                for impl in pkg.implementations:
                    if impl.readiness == ReadinessStatus.INVALID:
                        continue
                    if backend and impl.backend != backend:
                        continue
                    if variant and impl.weight_variant != variant:
                        continue
                    matched_any = True
                    resources.extend(_impl_to_res(impl))
                if not matched_any and (backend or variant):
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"No implementation of model {target!r} matched filter backend={backend!r}, variant={variant!r}.",
                    )
            elif target in self.tasks:
                found = True
                task = self.tasks[target]
                if task.readiness == ReadinessStatus.INVALID:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Task {target!r} is invalid: {task.invalid_reason}",
                    )
                if task.mode == "comfyui_passthrough":
                    comfy = self.backends.get("comfyui")
                    if comfy:
                        resources.extend(_env_to_res(comfy.default_env_profile))
                else:
                    matched_any = False
                    for impl in self._implementations.values():
                        if impl.readiness == ReadinessStatus.INVALID:
                            continue
                        if target not in impl.tasks:
                            continue
                        if backend and impl.backend != backend:
                            continue
                        if variant and impl.weight_variant != variant:
                            continue
                        matched_any = True
                        resources.extend(_impl_to_res(impl))
                    if not matched_any and (backend or variant):
                        raise CastError(
                            ErrorCode.INVALID_INPUT,
                            f"No implementation of task {target!r} matched filter backend={backend!r}, variant={variant!r}.",
                        )
            elif target in self.backends:
                found = True
                b = self.backends[target]
                if b.readiness == ReadinessStatus.INVALID:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Backend {target!r} is invalid: {b.invalid_reason}",
                    )
                resources.extend(_env_to_res(b.default_env_profile))
            elif target in self.env_profiles:
                found = True
                env = self.env_profiles[target]
                if env.readiness == ReadinessStatus.INVALID:
                    raise CastError(
                        ErrorCode.INVALID_INPUT,
                        f"Env profile {target!r} is invalid: {env.invalid_reason}",
                    )
                resources.extend(_env_to_res(env.env_profile_id))

            if not found:
                raise CastError(
                    ErrorCode.NOT_FOUND,
                    f"Pull target not found in models, tasks, backends, or env_profiles: {target!r}",
                )

            seen: set[tuple[str, str]] = set()
            deduped: list[MissingResource] = []
            for r in resources:
                key = (r.resource_type, r.resource_id)
                if key not in seen:
                    seen.add(key)
                    deduped.append(r)
            return deduped
