"""Shared pytest fixtures and lightweight helpers for Cast Runtime tests."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from cast_runtime.config import RuntimeConfig, default_repo_root
from cast_runtime.registry.registry import CapabilityRegistry
from cast_runtime.storage.store import StorageManager


@pytest.fixture
def repo_root() -> Path:
    return default_repo_root()


def copy_declarations(src_repo: Path, dst_repo: Path) -> Path:
    """Copy runtime.yaml, registry/, and backends/ into an isolated temp repo."""
    dst_repo.mkdir(parents=True, exist_ok=True)
    runtime_cfg = src_repo / "runtime.yaml"
    if runtime_cfg.is_file():
        shutil.copy2(runtime_cfg, dst_repo / "runtime.yaml")
    for name in ("registry", "backends"):
        src = src_repo / name
        if src.is_dir():
            shutil.copytree(src, dst_repo / name, dirs_exist_ok=True)
    return dst_repo


def _create_stub_weight_file(target: Path, size_bytes: int | None, tag: str) -> None:
    """Create a tiny stub weight file (never allocates multi-GB files on disk)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(f"stub-weight:{tag}".encode("utf-8"))


def mark_all_resources_ready(config: RuntimeConfig, registry: CapabilityRegistry) -> None:
    """Create lightweight stub env markers and sparse weight files so all valid items become ready."""
    config.ensure_data_dirs()

    for env in registry.list_env_profiles():
        if env.readiness.value == "invalid":
            continue
        env_root = config.envs_dir / env.env_profile_id
        env_root.mkdir(parents=True, exist_ok=True)
        marker: dict[str, Any] = {
            "env_profile_id": env.env_profile_id,
            "env_lock_hash": env.env_lock_hash,
            "python_executable": sys.executable,
        }
        if env.engine_source:
            eng_dir = env_root / "engine"
            eng_dir.mkdir(parents=True, exist_ok=True)
            (eng_dir / "main.py").write_text("# stub comfyui entrypoint\n", encoding="utf-8")
            marker["engine_dir"] = str(eng_dir)
        (env_root / ".ready.json").write_text(json.dumps(marker), encoding="utf-8")

    # Create stub weight files matching declared size_bytes via sparse files (0 disk usage, never download real weights)
    for impl in registry.list_valid_implementations(ready_only=False):
        for wf in impl.weight_files:
            target = Path(wf["local_path"])
            if not target.exists():
                _create_stub_weight_file(target, wf.get("size_bytes"), wf["target_path"])

    registry.reload()


def make_test_png(path: Path, width: int = 64, height: int = 64, color: tuple[int, int, int] = (32, 128, 224)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=color)
    img.save(path, format="PNG")
    return path


def make_test_npy(path: Path, shape: tuple[int, ...] = (4, 1024), dtype: str = "float32") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros(shape, dtype=dtype)
    np.save(path, arr)
    return path


@pytest.fixture
def isolated_config(tmp_path: Path, repo_root: Path) -> RuntimeConfig:
    cfg = RuntimeConfig(
        repo_root=repo_root,
        data_dir=tmp_path / "data",
        host="127.0.0.1",
        port=8421,
        device="cuda:0",
        idle_timeout_sec=300,
    )
    cfg.ensure_data_dirs()
    return cfg


@pytest.fixture
def copied_repo_config(tmp_path: Path, repo_root: Path) -> RuntimeConfig:
    isolated_repo = copy_declarations(repo_root, tmp_path / "repo")
    cfg = RuntimeConfig(
        repo_root=isolated_repo,
        data_dir=tmp_path / "data",
        host="127.0.0.1",
        port=8421,
        device="cuda:0",
    )
    cfg.ensure_data_dirs()
    return cfg


@pytest.fixture
def ready_env(isolated_config: RuntimeConfig) -> tuple[RuntimeConfig, StorageManager, CapabilityRegistry]:
    storage = StorageManager(isolated_config)
    registry = CapabilityRegistry(isolated_config)
    mark_all_resources_ready(isolated_config, registry)
    return isolated_config, storage, registry
