"""Runtime configuration loader and canonical path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from cast_runtime.errors import CastError, ErrorCode


def default_repo_root() -> Path:
    # src/cast_runtime/config.py -> repo root is 3 levels up
    return Path(__file__).resolve().parents[2]


class RuntimeConfig(BaseModel):
    repo_root: Path = Field(default_factory=default_repo_root)
    data_dir: Path = Field(default_factory=lambda: Path("D:/castnine-data"))
    host: str = "127.0.0.1"
    port: int = 8421
    device: str = "cuda:0"
    idle_timeout_sec: int = 300
    poll_interval_sec: float = 2.0
    default_timeout_sec: int = 1800
    gc_default_max_age_days: int = 7
    gc_default_max_size_bytes: int | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "cast_runtime.db"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def temp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def weights_dir(self) -> Path:
        return self.data_dir / "weights"

    @property
    def envs_dir(self) -> Path:
        return self.data_dir / "envs"

    @property
    def locks_dir(self) -> Path:
        return self.data_dir / "locks"

    @property
    def registry_dir(self) -> Path:
        return self.repo_root / "registry"

    @property
    def artifact_types_dir(self) -> Path:
        return self.registry_dir / "artifacts"

    @property
    def env_templates_dir(self) -> Path:
        return self.registry_dir / "envs"

    @property
    def backends_dir(self) -> Path:
        return self.repo_root / "backends"

    @property
    def models_dir(self) -> Path:
        return self.registry_dir / "models"

    @property
    def tasks_dir(self) -> Path:
        return self.registry_dir / "tasks"

    def ensure_data_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.artifacts_dir,
            self.temp_dir,
            self.weights_dir,
            self.envs_dir,
            self.locks_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def load_runtime_config(
    config_path: str | Path | None = None,
    *,
    overrides: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> RuntimeConfig:
    root = Path(repo_root).resolve() if repo_root else default_repo_root()
    path = Path(config_path) if config_path else root / "runtime.yaml"
    raw: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise CastError(
                    ErrorCode.INVALID_INPUT,
                    f"Runtime config file must be a YAML mapping: {path}",
                )
            raw = dict(loaded)
    elif config_path is not None:
        raise CastError(
            ErrorCode.NOT_FOUND,
            f"Runtime config file not found: {path}",
        )

    raw.setdefault("repo_root", root)
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                raw[k] = v

    if "data_dir" in raw and not isinstance(raw["data_dir"], Path):
        raw["data_dir"] = Path(str(raw["data_dir"]))
    if "repo_root" in raw and not isinstance(raw["repo_root"], Path):
        raw["repo_root"] = Path(str(raw["repo_root"])).resolve()

    return RuntimeConfig.model_validate(raw)
