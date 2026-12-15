"""Cast Runtime CLI (`cast`) exposing offline management and server-backed commands."""

from __future__ import annotations

import json
import re
import shutil
import signal
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from cast_runtime.config import load_runtime_config
from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import ProgressEvent, RunRecord, RunStatus
from cast_runtime.registry import CapabilityRegistry, ResourcePuller
from cast_runtime.sdk import CastClient
from cast_runtime.workers.probe import sample_hardware

app = typer.Typer(
    name="cast",
    help="Cast Runtime — unified local visual inference engine CLI.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


def _default_server_url(config_path: Path | None = None) -> str:
    try:
        cfg = load_runtime_config(config_path)
        return cfg.base_url
    except Exception:
        return "http://127.0.0.1:8421/v1"


def _make_client(server: str | None) -> CastClient:
    url = server or _default_server_url()
    return CastClient(base_url=url)


def _print_json(data: Any) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _handle_error(exc: Exception, *, as_json: bool = False) -> None:
    if isinstance(exc, CastError):
        if as_json:
            _print_json(exc.to_dict())
        else:
            err_console.print(f"[red][{exc.code.value}][/red] {exc.message}")
            if exc.hint:
                err_console.print(f"[yellow]Hint:[/yellow] {exc.hint}")
        raise typer.Exit(code=1)
    if as_json:
        _print_json({"code": "CLI_ERROR", "message": str(exc)})
    else:
        err_console.print(f"[red]Error:[/red] {exc}")
    raise typer.Exit(code=1)


def _parse_kv_pairs(items: list[str], *, parse_yaml_values: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for raw in items:
        if "=" not in raw:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Expected KEY=VALUE format, got {raw!r}.",
            )
        key, val_str = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise CastError(ErrorCode.INVALID_INPUT, f"Empty key in {raw!r}.")
        if parse_yaml_values:
            try:
                val = yaml.safe_load(val_str)
            except Exception:
                val = val_str
        else:
            val = val_str
        result[key] = val
    return result


def _parse_overrides(items: list[str]) -> dict[str, Any]:
    """Parse `--override k=v` into structured overrides dict (params/options/quality/budget)."""
    overrides: dict[str, Any] = {}
    for key, val in _parse_kv_pairs(items, parse_yaml_values=True).items():
        if "." in key:
            section, subkey = key.split(".", 1)
            if section in {"params", "options", "quality", "budget"}:
                overrides.setdefault(section, {})[subkey] = val
                continue
        overrides.setdefault("params", {})[key] = val
    return overrides


def _parse_age_days(spec: str | None) -> float | None:
    if spec is None:
        return None
    text = spec.strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhd]?)", text)
    if not m:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Invalid --max-age value {spec!r}; expected e.g. 7d, 24h, 30m, 0d.",
        )
    value = float(m.group(1))
    unit = m.group(2) or "d"
    factors = {"d": 1.0, "h": 1.0 / 24.0, "m": 1.0 / 1440.0, "s": 1.0 / 86400.0}
    return value * factors[unit]


def _parse_size_bytes(spec: str | None) -> int | None:
    if spec is None:
        return None
    text = spec.strip().upper()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(B|KB|KIB|MB|MIB|GB|GIB|TB|TIB)?", text)
    if not m:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Invalid --max-size value {spec!r}; expected e.g. 50GB, 512MB, 1048576.",
        )
    value = float(m.group(1))
    unit = m.group(2) or "B"
    scales = {
        "B": 1,
        "KB": 1000,
        "KIB": 1024,
        "MB": 1000**2,
        "MIB": 1024**2,
        "GB": 1000**3,
        "GIB": 1024**3,
        "TB": 1000**4,
        "TIB": 1024**4,
    }
    return int(value * scales[unit])


def _render_run(
    run: RunRecord,
    *,
    client: CastClient | None = None,
    server: str | None = None,
) -> None:
    console.print(f"[bold]Run:[/bold] {run.run_id}   [bold]Status:[/bold] {run.status.value}")
    if run.parent_run_id:
        console.print(f"[bold]Parent Run:[/bold] {run.parent_run_id}")
    if run.error:
        console.print(
            f"[red]Error [{run.error.code.value}]:[/red] {run.error.message}"
            + (f"  (hint: {run.error.hint})" if run.error.hint else "")
        )

    table = Table(title="Steps")
    table.add_column("Step")
    table.add_column("Status")
    table.add_column("Model / Impl")
    table.add_column("Backend")
    table.add_column("Cache")
    table.add_column("Outputs")
    table.add_column("Error")

    output_items: list[tuple[str, str, str]] = []
    for step in run.steps:
        outputs_str = (
            ", ".join(f"{k}={v}" for k, v in step.outputs.items()) if step.outputs else "-"
        )
        for port, art_id in (step.outputs or {}).items():
            output_items.append((step.step_id, port, art_id))
        err_str = f"{step.error.code.value}: {step.error.message}" if step.error else "-"
        table.add_row(
            step.step_id,
            step.status.value,
            f"{step.model_id} ({step.implementation_id})",
            step.backend_id,
            "HIT" if step.cache_hit else "-",
            outputs_str,
            err_str,
        )
    console.print(table)

    if output_items:
        base_url = (client.base_url if client is not None else (server or _default_server_url())).rstrip("/")
        try:
            artifacts_dir = load_runtime_config().artifacts_dir
        except Exception:
            artifacts_dir = None

        console.print("[bold]Output Artifacts:[/bold]")
        for step_id, port, art_id in output_items:
            http_url = f"{base_url}/artifacts/{art_id}/content"
            local_path: Path | None = None
            if client is not None and artifacts_dir is not None:
                try:
                    art = client.get_artifact(art_id)
                    candidate = (artifacts_dir / art.file_path).resolve()
                    if candidate.is_file():
                        local_path = candidate
                except Exception:
                    local_path = None
            console.print(f"  \\[{step_id}.{port}] {art_id}", soft_wrap=True)
            if local_path is not None:
                file_uri = local_path.as_uri()
                console.print(f"    Local: [link={file_uri}]{local_path}[/link]", soft_wrap=True)
            console.print(f"    HTTP:  [link={http_url}]{http_url}[/link]", soft_wrap=True)


# ---------------------------------------------------------------------------
# Offline local management commands
# ---------------------------------------------------------------------------


@app.command("doctor")
def cmd_doctor(
    device: str | None = typer.Option(None, "--device", help="Target GPU device id, e.g. cuda:0."),
    config: Path | None = typer.Option(None, "--config", help="Path to runtime.yaml."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON diagnostics."),
) -> None:
    """Check GPU, VRAM/RAM, uv, FFmpeg, shared weights directory, and backend readiness offline."""
    try:
        cfg = load_runtime_config(config, overrides={"device": device} if device else None)
        registry = CapabilityRegistry(cfg)
        hw = sample_hardware(device_id=cfg.device)

        uv_path = shutil.which("uv")
        ffmpeg_path = shutil.which("ffmpeg")
        ffprobe_path = shutil.which("ffprobe")
        nvidia_smi_path = shutil.which("nvidia-smi")

        backends_diag = [
            {
                "backend_id": b.backend_id,
                "engine_version": b.engine_version,
                "default_env_profile": b.default_env_profile,
                "readiness": b.readiness.value,
                "invalid_reason": b.invalid_reason,
                "missing_resources": [m.model_dump(mode="json") for m in b.missing_resources],
            }
            for b in registry.list_backends()
        ]
        envs_diag = [
            {
                "env_profile_id": e.env_profile_id,
                "backend_id": e.backend_id,
                "python_version": e.python_version,
                "readiness": e.readiness.value,
                "invalid_reason": e.invalid_reason,
            }
            for e in registry.list_env_profiles()
        ]

        report = {
            "device": cfg.device,
            "hardware": hw.model_dump(mode="json"),
            "tools": {
                "uv": uv_path,
                "ffmpeg": ffmpeg_path,
                "ffprobe": ffprobe_path,
                "nvidia_smi": nvidia_smi_path,
            },
            "paths": {
                "data_dir": str(cfg.data_dir),
                "weights_dir": str(cfg.weights_dir),
                "weights_dir_exists": cfg.weights_dir.is_dir(),
                "envs_dir": str(cfg.envs_dir),
                "envs_dir_exists": cfg.envs_dir.is_dir(),
            },
            "backends": backends_diag,
            "env_profiles": envs_diag,
        }

        if as_json:
            _print_json(report)
            return

        cc_label = f", cc={hw.compute_capability}" if hw.compute_capability else ""
        console.print(f"[bold]Target Device:[/bold] {hw.device_id} ({hw.device_name}{cc_label})")
        console.print(
            f"[bold]VRAM (MiB):[/bold] free={hw.vram_free_mib} / used={hw.vram_used_mib} / total={hw.vram_total_mib}"
        )
        console.print(
            f"[bold]Host RAM (MiB):[/bold] available={hw.host_ram_available_mib} / total={hw.host_ram_total_mib}"
        )
        console.print(
            f"[bold]Binaries:[/bold] uv={'OK' if uv_path else 'MISSING'}, "
            f"ffmpeg={'OK' if ffmpeg_path else 'MISSING'}, "
            f"ffprobe={'OK' if ffprobe_path else 'MISSING'}"
        )
        console.print(
            f"[bold]Weights Dir:[/bold] {cfg.weights_dir} ({'exists' if cfg.weights_dir.is_dir() else 'not created yet'})"
        )

        table = Table(title="Backends Readiness")
        table.add_column("Backend")
        table.add_column("Engine")
        table.add_column("Default Env")
        table.add_column("Status")
        table.add_column("Notes")
        for b in backends_diag:
            note = b["invalid_reason"] or (
                f"{len(b['missing_resources'])} missing resource(s)" if b["missing_resources"] else "ok"
            )
            table.add_row(
                b["backend_id"],
                b["engine_version"],
                b["default_env_profile"],
                b["readiness"],
                note,
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


def _format_human_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def _truncate_progress_label(text: str, max_len: int = 52) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


class _LiveProgressDisplay:
    """Renders live Rich progress bars for byte downloads, step counts, and subprocess streams."""

    def __init__(self, target_console: Console) -> None:
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}", justify="left"),
            BarColumn(bar_width=24),
            TextColumn("{task.fields[detail]}"),
            TimeElapsedColumn(),
            console=target_console,
            transient=True,
        )
        self._tasks: dict[str, TaskID] = {}

    def __enter__(self) -> "_LiveProgressDisplay":
        self._progress.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._progress.__exit__(exc_type, exc, tb)

    def update(self, key: str, message: str, current: int | None, total: int | None) -> None:
        label = _truncate_progress_label(message)
        if current is not None and total and total > 0:
            if total >= 1024 * 1024:
                pct = min(100.0, (current / total) * 100.0)
                detail = f"{_format_human_bytes(current)} / {_format_human_bytes(total)} ({pct:.1f}%)"
            else:
                pct = min(100.0, (current / total) * 100.0)
                detail = f"{current}/{total} ({pct:.0f}%)"
            if key not in self._tasks:
                self._tasks[key] = self._progress.add_task(label, total=total, completed=current, detail=detail)
            else:
                self._progress.update(self._tasks[key], description=label, total=total, completed=current, detail=detail)
        else:
            if key not in self._tasks:
                self._tasks[key] = self._progress.add_task(label, total=None, detail="")
            else:
                self._progress.update(self._tasks[key], description=label, total=None, detail="")


def _pull_progress_key(
    message: str,
    total: int | None,
    *,
    overall_key: str,
    activity_key: str,
) -> str:
    """Group large-file updates onto one row per file; collapse tiny config files onto one compact row."""
    is_small_file = (total is not None and 0 < total < 1024 * 1024) or (
        "configs/" in message or message.endswith((".json", ".txt", ".yaml", ".yml"))
    )
    if message.startswith("Downloading "):
        return "__small_files__" if is_small_file else f"file:{message[len('Downloading '):].strip()}"
    if message.startswith("Resuming "):
        rest = message[len("Resuming "):]
        target = rest.split(" (retry ", 1)[0].strip()
        return "__small_files__" if is_small_file else f"file:{target}"
    if message.startswith("Verifying sha256: "):
        return f"file:{message[len('Verifying sha256: '):].strip()}"
    if (
        message.startswith("Preparing ")
        or message.startswith("Prepared ")
        or message == "Resource preparation complete"
    ):
        return overall_key
    return activity_key


@app.command("pull")
def cmd_pull(
    target: str = typer.Argument(..., help="Target model_id, task_id, backend_id, or env_profile_id."),
    backend: str | None = typer.Option(None, "--backend", help="Restrict pull to a specific backend."),
    variant: str | None = typer.Option(None, "--variant", help="Restrict pull to a specific weight variant."),
    verify_only: bool = typer.Option(False, "--verify-only", help="Only verify existing weights/envs without downloading."),
    config: Path | None = typer.Option(None, "--config", help="Path to runtime.yaml."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON result."),
) -> None:
    """Pull locked weights and build isolated uv environments offline under local file locks."""
    try:
        cfg = load_runtime_config(config)
        registry = CapabilityRegistry(cfg)
        puller = ResourcePuller(cfg, registry)

        if as_json:
            result = puller.pull_target(target, backend=backend, variant=variant, verify_only=verify_only)
            _print_json(result)
            return

        with _LiveProgressDisplay(console) as live:
            def _on_progress(message: str, current: int | None, total: int | None) -> None:
                key = _pull_progress_key(message, total, overall_key="__overall__", activity_key="__activity__")
                live.update(key, message, current, total)

            result = puller.pull_target(
                target,
                backend=backend,
                variant=variant,
                verify_only=verify_only,
                progress_cb=_on_progress,
            )

        console.print(
            f"[green]Pull complete[/green] for {target!r}: "
            f"prepared={len(result['completed'])}, already_ready={len(result['already_ready'])}"
        )
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("serve")
def cmd_serve(
    host: str | None = typer.Option(None, "--host", help="Bind host (default 127.0.0.1)."),
    port: int | None = typer.Option(None, "--port", help="Bind port (default 8421)."),
    device: str | None = typer.Option(None, "--device", help="Single target GPU device (default cuda:0)."),
    config: Path | None = typer.Option(None, "--config", help="Path to runtime.yaml."),
) -> None:
    """Start the single local Cast Runtime HTTP service."""
    import uvicorn

    from cast_runtime.api.app import create_app

    try:
        overrides = {
            k: v
            for k, v in {"host": host, "port": port, "device": device}.items()
            if v is not None
        }
        cfg = load_runtime_config(config, overrides=overrides)
        fastapi_app = create_app(cfg)
        console.print(
            f"[bold green]Cast Runtime[/bold green] listening on http://{cfg.host}:{cfg.port}/v1 (device={cfg.device})"
        )
        uvicorn.run(fastapi_app, host=cfg.host, port=cfg.port, log_level="info")
    except Exception as exc:
        _handle_error(exc)


# ---------------------------------------------------------------------------
# Server-backed discovery, planning, execution & control commands
# ---------------------------------------------------------------------------


@app.command("models")
def cmd_models(
    ready_only: bool = typer.Option(False, "--ready-only", help="Show only ready models."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """List registered models, operations, tasks, backends, and readiness diagnostics."""
    try:
        with _make_client(server) as client:
            models = client.list_models(ready_only=ready_only)
        if as_json:
            _print_json(models)
            return
        table = Table(title="Models")
        table.add_column("Model ID")
        table.add_column("Version")
        table.add_column("Status")
        table.add_column("Implementations")
        for m in models:
            impls = ", ".join(
                f"{i['id']}[{i['backend']}:{i['readiness']}]" for i in m.get("implementations", [])
            )
            table.add_row(m["model_id"], m.get("package_version", ""), m["readiness"], impls)
        console.print(table)
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("tasks")
def cmd_tasks(
    ready_only: bool = typer.Option(False, "--ready-only", help="Show only ready tasks."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """List registered public TaskType contracts, recipes, and readiness diagnostics."""
    try:
        with _make_client(server) as client:
            tasks = client.list_tasks(ready_only=ready_only)
        if as_json:
            _print_json(tasks)
            return
        table = Table(title="Tasks")
        table.add_column("Task ID")
        table.add_column("Mode")
        table.add_column("Status")
        table.add_column("Recipes")
        table.add_column("Description")
        for t in tasks:
            recipes_str = ", ".join(
                f"{r['recipe_id']}[{r['readiness']}]" for r in t.get("recipes", [])
            ) or "-"
            table.add_row(
                t["task_id"],
                t.get("mode", "declarative"),
                t.get("readiness", ""),
                recipes_str,
                t.get("description", ""),
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("plan")
def cmd_plan(
    workflow_file: Path = typer.Argument(..., help="Path to workflow YAML file."),
    device: str | None = typer.Option(None, "--device", help="Override target device."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON ExecutionPlan."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """Dry-run planner & validation gate without loading weights or enqueuing."""
    try:
        with _make_client(server) as client:
            plan = client.plan(workflow_file, device=device)
        if as_json:
            _print_json(plan.model_dump(mode="json"))
            return
        console.print(
            f"[bold]Plan:[/bold] {plan.plan_id}   [bold]Device:[/bold] {plan.target_device} ({plan.device_name})"
        )
        table = Table(title="Frozen Steps")
        table.add_column("Step")
        table.add_column("Model")
        table.add_column("Implementation")
        table.add_column("Backend")
        table.add_column("Env Profile")
        table.add_column("Seed")
        for s in plan.steps:
            table.add_row(
                s.step_id,
                s.model_id,
                s.implementation_id,
                s.backend_id,
                s.env_profile_id,
                str(s.seed) if s.seed is not None else "-",
            )
        console.print(table)
        if plan.missing_resources:
            console.print(f"[yellow]Missing resources:[/yellow] {len(plan.missing_resources)}")
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("run")
def cmd_run(
    workflow_file: Path | None = typer.Argument(None, help="Path to workflow YAML file."),
    model: str | None = typer.Option(None, "--model", help="Model ID (for model or task step)."),
    op: str | None = typer.Option(None, "--op", help="Operation name (required with --model for model step)."),
    task: str | None = typer.Option(None, "--task", help="Public TaskType ID, e.g. text-to-image@1 or comfyui-workflow@1."),
    recipe: str | None = typer.Option(None, "--recipe", help="Optional recipe ID within a task."),
    unit: str | None = typer.Option(None, "--unit", help="Optional Model x Engine unit_id (e.g. z-image-turbo@comfyui-generate)."),
    variant: str | None = typer.Option(None, "--variant", help="Optional weight_variant ID (e.g. comfyui_int8)."),
    backend: str | None = typer.Option(None, "--backend", help="Backend selector (or 'auto')."),
    profile: str | None = typer.Option(None, "--profile", help="Named implementation profile."),
    inputs: list[str] = typer.Option([], "--input", help="Input port binding port=path_or_artifact_id."),
    params: list[str] = typer.Option([], "--param", help="Step parameter key=value."),
    options: list[str] = typer.Option([], "--option", help="Step runtime option key=value."),
    auto_pull: bool = typer.Option(False, "--auto-pull", help="Pull missing weights/envs before enqueuing."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Skip step_cache lookup (still writes back on success)."),
    detach: bool = typer.Option(False, "--detach", help="Return immediately after submission."),
    idempotency_key: str | None = typer.Option(None, "--idempotency-key", help="Optional Idempotency-Key header."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """Submit a workflow, model operation, or public task (including comfyui-workflow@1) to the local server."""
    try:
        modes = sum(
            [
                workflow_file is not None,
                task is not None,
                (model is not None and op is not None and task is None),
            ]
        )
        if modes != 1:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                "Specify exactly one of <workflow.yaml>, --model/--op, or --task.",
            )

        if workflow_file is not None and any(
            [recipe, unit, variant, backend, profile, inputs, params, options]
        ):
            raise CastError(
                ErrorCode.INVALID_INPUT,
                "Step-level flags (--backend, --profile, --recipe, --unit, --variant, --input, --param, --option) "
                "cannot be combined with a workflow YAML file.",
            )

        parsed_inputs = _parse_kv_pairs(inputs, parse_yaml_values=False)
        parsed_params = _parse_kv_pairs(params, parse_yaml_values=True)
        parsed_options = _parse_kv_pairs(options, parse_yaml_values=True)

        # Allow passing a local JSON file path to `--param workflow_api_json=./graph.api.json`.
        if (
            task == "comfyui-workflow@1"
            and isinstance(parsed_params.get("workflow_api_json"), str)
            and Path(parsed_params["workflow_api_json"]).is_file()
        ):
            graph_path = Path(parsed_params["workflow_api_json"])
            parsed_params["workflow_api_json"] = json.loads(graph_path.read_text(encoding="utf-8"))

        with _make_client(server) as client:
            if workflow_file is not None:
                run = client.run_workflow(
                    workflow_file,
                    reuse_cache=False if no_cache else None,
                    auto_pull=True if auto_pull else None,
                    idempotency_key=idempotency_key,
                )
            elif task is not None:
                run = client.run_task(
                    task=task,
                    inputs=parsed_inputs,
                    params=parsed_params,
                    model=model or "auto",
                    backend=backend or "auto",
                    options=parsed_options,
                    reuse_cache=not no_cache,
                    auto_pull=auto_pull,
                    recipe=recipe,
                    unit_id=unit,
                    weight_variant=variant,
                    profile=profile,
                    idempotency_key=idempotency_key,
                )
            else:
                assert model is not None and op is not None
                run = client.run_model(
                    model=model,
                    operation=op,
                    inputs=parsed_inputs,
                    params=parsed_params,
                    options=parsed_options,
                    reuse_cache=not no_cache,
                    auto_pull=auto_pull,
                    unit_id=unit,
                    weight_variant=variant,
                    backend=backend,
                    profile=profile,
                    idempotency_key=idempotency_key,
                )

            if detach:
                if as_json:
                    _print_json(run.model_dump(mode="json"))
                else:
                    console.print(f"Submitted run [bold]{run.run_id}[/bold] (status={run.status.value})")
                return

            if not as_json:
                console.print(f"Submitted run [bold]{run.run_id}[/bold] (status={run.status.value}); waiting...")

            # Forward Ctrl+C as formal cancel request without terminating the server.
            cancel_sent = False
            prev_handler = signal.getsignal(signal.SIGINT)

            def _sigint_handler(_signum: int, _frame: Any) -> None:
                nonlocal cancel_sent
                if not cancel_sent:
                    cancel_sent = True
                    if not as_json:
                        err_console.print(f"\n[yellow]Ctrl+C received — sending cancel for {run.run_id}...[/yellow]")
                    try:
                        client.cancel(run.run_id)
                    except Exception as cexc:
                        err_console.print(f"[red]Cancel request failed:[/red] {cexc}")
                else:
                    raise KeyboardInterrupt

            signal.signal(signal.SIGINT, _sigint_handler)
            try:
                if as_json:
                    final_run = client.wait(run.run_id)
                else:
                    with _LiveProgressDisplay(console) as live:
                        live.update("__run__", f"Run {run.run_id} ({run.status.value})", None, None)

                        def _on_event(ev: ProgressEvent) -> None:
                            msg = ev.message or ev.event_type
                            if ev.event_type == "pulling":
                                key = _pull_progress_key(
                                    msg, ev.total, overall_key="__pull_overall__", activity_key="__pull_activity__"
                                )
                                live.update(key, msg, ev.current, ev.total)
                            elif ev.step_id:
                                live.update(f"step:{ev.step_id}", f"[{ev.step_id}] {msg}", ev.current, ev.total)
                            else:
                                live.update("__run__", f"{ev.event_type}: {msg}", ev.current, ev.total)

                        final_run = client.wait(run.run_id, on_event=_on_event)
            finally:
                signal.signal(signal.SIGINT, prev_handler)

            if not as_json:
                _render_run(final_run, client=client, server=server)

        if as_json:
            _print_json(final_run.model_dump(mode="json"))

        if final_run.status != RunStatus.SUCCEEDED:
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("status")
def cmd_status(
    run_id: str = typer.Argument(..., help="Run ID to inspect."),
    watch: bool = typer.Option(False, "--watch", help="Stream events until the run reaches a stop state."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """Show run status, steps, cache hits, artifact IDs, and structured errors."""
    try:
        with _make_client(server) as client:
            if watch:
                if as_json:
                    run = client.wait(run_id)
                else:
                    with _LiveProgressDisplay(console) as live:
                        live.update("__run__", f"Watching {run_id}", None, None)

                        def _on_event(ev: ProgressEvent) -> None:
                            msg = ev.message or ev.event_type
                            key = (
                                _pull_progress_key(
                                    msg, ev.total, overall_key="__pull_overall__", activity_key="__pull_activity__"
                                )
                                if ev.event_type == "pulling"
                                else (f"step:{ev.step_id}" if ev.step_id else f"ev:{ev.event_type}")
                            )
                            prefix = f"[{ev.step_id}] " if ev.step_id else ""
                            live.update(key, f"{prefix}{msg}", ev.current, ev.total)

                        run = client.wait(run_id, on_event=_on_event)
            else:
                run = client.get_run(run_id)
            if not as_json:
                _render_run(run, client=client, server=server)
        if as_json:
            _print_json(run.model_dump(mode="json"))
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("queue")
def cmd_queue(
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """Display running steps, queued workflows, ready steps, alive workers, and live VRAM."""
    try:
        with _make_client(server) as client:
            q = client.get_queue()
        if as_json:
            _print_json(q.model_dump(mode="json"))
            return

        console.print(
            f"[bold]Device Frozen:[/bold] {q.device_frozen}"
            + (f" (by {q.frozen_by_run_id})" if q.frozen_by_run_id else "")
        )
        if q.hardware:
            hw = q.hardware
            console.print(
                f"[bold]Hardware:[/bold] {hw.device_id} ({hw.device_name}) | "
                f"VRAM free={hw.vram_free_mib}/{hw.vram_total_mib} MiB | "
                f"RAM free={hw.host_ram_available_mib}/{hw.host_ram_total_mib} MiB"
            )
        console.print(
            f"[bold]Pulling Runs:[/bold] {len(q.pulling_run_ids)}   "
            f"[bold]Queued Runs:[/bold] {len(q.queued_run_ids)}   "
            f"[bold]Running Steps:[/bold] {len(q.running_steps)}   "
            f"[bold]Ready Steps:[/bold] {len(q.ready_steps)}   "
            f"[bold]Alive Workers:[/bold] {len(q.alive_workers)}"
        )
        if q.running_steps or q.ready_steps:
            table = Table(title="Active / Ready Steps")
            table.add_column("Run ID")
            table.add_column("Step")
            table.add_column("Status")
            table.add_column("Backend")
            table.add_column("Model")
            table.add_column("Wait (s)")
            for s in [*q.running_steps, *q.ready_steps]:
                table.add_row(
                    s.run_id,
                    s.step_id,
                    s.status.value,
                    s.backend_id,
                    s.model_id,
                    f"{s.wait_sec:.1f}",
                )
            console.print(table)
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("cancel")
def cmd_cancel(
    run_id: str = typer.Argument(..., help="Run ID to cancel."),
    wait: bool = typer.Option(False, "--wait", help="Wait until cancellation finishes."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """Cancel a pulling, queued, or running workflow."""
    try:
        with _make_client(server) as client:
            run = client.cancel(run_id)
            if wait and run.status == RunStatus.CANCELLING:
                run = client.wait(run_id)
        if as_json:
            _print_json(run.model_dump(mode="json"))
        else:
            console.print(f"Run [bold]{run.run_id}[/bold] status: {run.status.value}")
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("retry")
def cmd_retry(
    run_id: str = typer.Argument(..., help="Failed or cancelled Run ID."),
    step: str = typer.Option(..., "--step", help="Target step_id to retry."),
    override: list[str] = typer.Option([], "--override", help="Override key=value (e.g. seed=99 or options.cpu_offload=model)."),
    detach: bool = typer.Option(False, "--detach", help="Return immediately after submitting retry run."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """Retry a single failed/cancelled step as an independent new run reusing verified upstream artifacts."""
    try:
        overrides = _parse_overrides(override) if override else None
        with _make_client(server) as client:
            new_run = client.retry(run_id, step_id=step, overrides=overrides)
            if not detach:
                new_run = client.wait(new_run.run_id)
            if not as_json:
                _render_run(new_run, client=client, server=server)
        if as_json:
            _print_json(new_run.model_dump(mode="json"))
        if not detach and new_run.status != RunStatus.SUCCEEDED:
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("reconcile")
def cmd_reconcile(
    run_id: str = typer.Argument(..., help="Run ID currently in unknown state."),
    action: str = typer.Option("probe", "--action", help="Reconcile action: probe or mark-failed."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """Explicitly reconcile an unknown run and unfreeze the target device once resolved."""
    try:
        normalized = action.strip().lower().replace("-", "_")
        if normalized not in {"probe", "mark_failed"}:
            raise CastError(
                ErrorCode.INVALID_INPUT,
                f"Invalid --action {action!r}; expected 'probe' or 'mark-failed'.",
            )
        with _make_client(server) as client:
            result = client.reconcile(run_id, action=normalized)
        if as_json:
            _print_json(result)
        else:
            run_status = (result.get("run") or {}).get("status", result.get("status"))
            console.print(
                f"Reconciled [bold]{run_id}[/bold] ({normalized}): "
                f"status={run_status}, reconciled={result.get('reconciled')}, "
                f"device_frozen={result.get('device_frozen')}"
            )
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


@app.command("gc")
def cmd_gc(
    max_age: str | None = typer.Option(None, "--max-age", help="Max age window, e.g. 7d, 24h, 0d."),
    max_size: str | None = typer.Option(None, "--max-size", help="Max artifact store size, e.g. 50GB."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report reclaimable items without deleting."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
    server: str | None = typer.Option(None, "--server", help="Override server base URL."),
) -> None:
    """Reclaim expired unreferenced artifacts, stale step_cache entries, orphans, and temp dirs."""
    try:
        max_age_days = _parse_age_days(max_age)
        max_size_bytes = _parse_size_bytes(max_size)
        with _make_client(server) as client:
            result = client.gc(
                max_age_days=max_age_days,
                max_size_bytes=max_size_bytes,
                dry_run=dry_run,
            )
        if as_json:
            _print_json(result)
        else:
            prefix = "[DRY RUN] " if result.get("dry_run") else ""
            console.print(
                f"{prefix}GC finished: deleted_artifacts={result.get('deleted_artifacts', 0)}, "
                f"deleted_physical_files={result.get('deleted_physical_files', 0)}, "
                f"deleted_orphan_files={result.get('deleted_orphan_files', 0)}, "
                f"pruned_cache_entries={result.get('pruned_cache_entries', 0)}, "
                f"reclaimed_bytes={result.get('reclaimed_bytes', 0)}"
            )
    except Exception as exc:
        _handle_error(exc, as_json=as_json)


if __name__ == "__main__":
    app()
