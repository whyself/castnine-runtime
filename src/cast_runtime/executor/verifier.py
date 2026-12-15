"""Mechanical artifact verifiers, metadata extraction, and built-in acceptance validators."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from cast_runtime.errors import CastError, ErrorCode
from cast_runtime.models import ArtifactKind, ArtifactRecord, FrozenStep, sha256_file

DEFAULT_ALLOWED_EXTENSIONS: dict[ArtifactKind, tuple[str, ...]] = {
    ArtifactKind.IMAGE: (".png", ".jpg", ".jpeg", ".webp"),
    ArtifactKind.VIDEO: (".mp4", ".mkv", ".mov", ".webm"),
    ArtifactKind.AUDIO: (".wav", ".flac", ".mp3"),
    ArtifactKind.MASK: (".png", ".npy", ".mp4"),
    ArtifactKind.TENSOR: (".safetensors", ".npy"),
    ArtifactKind.TEXT: (".txt", ".srt", ".vtt"),
    ArtifactKind.JSON: (".json",),
}

DEFAULT_REQUIRED_METADATA: dict[ArtifactKind, tuple[str, ...]] = {
    ArtifactKind.IMAGE: ("width", "height", "channels", "color_space"),
    ArtifactKind.VIDEO: ("width", "height", "fps", "frame_count", "duration_sec", "codec", "has_audio"),
    ArtifactKind.AUDIO: ("sample_rate", "channels", "duration_sec", "codec"),
    ArtifactKind.MASK: ("width", "height", "frame_count", "value_range"),
    ArtifactKind.TENSOR: ("dtype", "shape", "axes", "representation"),
    ArtifactKind.TEXT: ("format", "char_count"),
    ArtifactKind.JSON: (),
}

_PIL_MODE_INFO: dict[str, tuple[int, str]] = {
    "1": (1, "grayscale"),
    "L": (1, "grayscale"),
    "P": (1, "palette"),
    "I": (1, "grayscale"),
    "I;16": (1, "grayscale"),
    "F": (1, "grayscale"),
    "LA": (2, "grayscale"),
    "RGB": (3, "sRGB"),
    "RGBA": (4, "sRGB"),
    "CMYK": (4, "CMYK"),
    "YCbCr": (3, "YCbCr"),
    "LAB": (3, "LAB"),
    "HSV": (3, "HSV"),
}

_SAFETENSORS_DTYPE_MAP: dict[str, str] = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "I16": "int16",
    "U16": "uint16",
    "F16": "float16",
    "BF16": "bfloat16",
    "I32": "int32",
    "U32": "uint32",
    "F32": "float32",
    "F64": "float64",
    "I64": "int64",
    "U64": "uint64",
}

_SAFETENSORS_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}


@dataclass(frozen=True)
class VerifiedOutput:
    port: str
    kind: ArtifactKind
    artifact_type: str
    path: Path
    sha256: str
    size_bytes: int
    metadata: dict[str, Any]


def _get_type_attr(type_def: Any, key: str, default: Any = None) -> Any:
    if type_def is None:
        return default
    if isinstance(type_def, dict):
        return type_def.get(key, default)
    return getattr(type_def, key, default)


def _parse_fraction(val: str | None) -> float:
    if not val:
        return 0.0
    if "/" in val:
        num_s, den_s = val.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return num / den if den != 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(val)
    except ValueError:
        return 0.0


def _run_ffprobe(path: Path, error_code: ErrorCode, step_id: str | None = None) -> dict[str, Any]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise CastError(
            error_code,
            f"ffprobe is not installed or not on PATH; cannot verify media file {path.name}",
            step_id=step_id,
            hint="Install FFmpeg/ffprobe and ensure it is available on PATH.",
        )
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise CastError(
            error_code,
            f"ffprobe failed to decode {path.name}: {proc.stderr.strip() or f'exit {proc.returncode}'}",
            step_id=step_id,
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise CastError(
            error_code,
            f"ffprobe returned invalid JSON for {path.name}: {exc}",
            step_id=step_id,
        ) from exc


def _inspect_image(path: Path, error_code: ErrorCode, step_id: str | None = None) -> dict[str, Any]:
    try:
        with Image.open(path) as img:
            img.load()
            width, height = img.size
            mode = img.mode
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CastError(
            error_code,
            f"Image decode failed for {path.name}: {exc}",
            step_id=step_id,
        ) from exc

    if width <= 0 or height <= 0:
        raise CastError(
            error_code,
            f"Invalid image dimensions ({width}x{height}) for {path.name}",
            step_id=step_id,
        )
    channels, color_space = _PIL_MODE_INFO.get(mode, (len(mode), mode))
    return {
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "color_space": color_space,
    }


def _inspect_video(path: Path, error_code: ErrorCode, step_id: str | None = None) -> dict[str, Any]:
    info = _run_ffprobe(path, error_code, step_id=step_id)
    streams = info.get("streams") or []
    fmt = info.get("format") or {}
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise CastError(error_code, f"No video stream found in {path.name}", step_id=step_id)

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    fps = _parse_fraction(video_stream.get("avg_frame_rate")) or _parse_fraction(
        video_stream.get("r_frame_rate")
    )
    duration = float(video_stream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw is not None and str(nb_frames_raw).isdigit():
        frame_count = int(nb_frames_raw)
    elif fps > 0 and duration > 0:
        frame_count = int(round(fps * duration))
    else:
        frame_count = 0

    if width <= 0 or height <= 0 or frame_count <= 0 or duration <= 0:
        raise CastError(
            error_code,
            f"Invalid video properties for {path.name}: {width}x{height}, frames={frame_count}, duration={duration}",
            step_id=step_id,
        )
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    codec = str(video_stream.get("codec_name") or "unknown")
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 4),
        "frame_count": frame_count,
        "duration_sec": round(duration, 4),
        "codec": codec,
        "has_audio": has_audio,
    }


def _inspect_audio(path: Path, error_code: ErrorCode, step_id: str | None = None) -> dict[str, Any]:
    if shutil.which("ffprobe"):
        info = _run_ffprobe(path, error_code, step_id=step_id)
        streams = info.get("streams") or []
        fmt = info.get("format") or {}
        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if audio_stream is None:
            raise CastError(error_code, f"No audio stream found in {path.name}", step_id=step_id)
        sample_rate = int(audio_stream.get("sample_rate") or 0)
        channels = int(audio_stream.get("channels") or 0)
        duration = float(audio_stream.get("duration") or fmt.get("duration") or 0.0)
        codec = str(audio_stream.get("codec_name") or "unknown")
    elif path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                sample_rate = int(wf.getframerate())
                channels = int(wf.getnchannels())
                nframes = int(wf.getnframes())
                duration = nframes / sample_rate if sample_rate > 0 else 0.0
                codec = f"pcm_{wf.getsampwidth() * 8}"
        except (wave.Error, OSError) as exc:
            raise CastError(
                error_code,
                f"WAV audio decode failed for {path.name}: {exc}",
                step_id=step_id,
            ) from exc
    else:
        raise CastError(
            error_code,
            f"ffprobe is required to verify audio file {path.name}",
            step_id=step_id,
        )

    if sample_rate <= 0 or channels <= 0 or duration <= 0:
        raise CastError(
            error_code,
            f"Invalid audio properties for {path.name}: sr={sample_rate}, ch={channels}, duration={duration}",
            step_id=step_id,
        )
    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "duration_sec": round(duration, 4),
        "codec": codec,
    }


def _inspect_mask(path: Path, error_code: ErrorCode, step_id: str | None = None) -> dict[str, Any]:
    ext = path.suffix.lower()
    if ext == ".png":
        try:
            with Image.open(path) as img:
                img.load()
                if img.mode not in {"1", "L", "I", "I;16", "F"}:
                    raise CastError(
                        error_code,
                        f"Mask image must be single-channel, got mode {img.mode!r} for {path.name}",
                        step_id=step_id,
                    )
                width, height = img.size
                arr = np.asarray(img)
        except CastError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise CastError(
                error_code,
                f"Mask image decode failed for {path.name}: {exc}",
                step_id=step_id,
            ) from exc
        if width <= 0 or height <= 0 or arr.size == 0:
            raise CastError(error_code, f"Empty or invalid mask image {path.name}", step_id=step_id)
        return {
            "width": int(width),
            "height": int(height),
            "frame_count": 1,
            "value_range": [float(arr.min()), float(arr.max())],
        }

    if ext == ".npy":
        try:
            arr = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise CastError(
                error_code,
                f"Mask numpy decode failed for {path.name}: {exc}",
                step_id=step_id,
            ) from exc
        if arr.size == 0:
            raise CastError(error_code, f"Mask array is empty in {path.name}", step_id=step_id)
        if arr.ndim == 2:
            height, width = int(arr.shape[0]), int(arr.shape[1])
            frame_count = 1
        elif arr.ndim == 3 and arr.shape[2] == 1:
            height, width = int(arr.shape[0]), int(arr.shape[1])
            frame_count = 1
        elif arr.ndim == 3:
            frame_count, height, width = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
        else:
            raise CastError(
                error_code,
                f"Mask array must be 2D (H,W) or 3D (F,H,W)/(H,W,1), got shape {list(arr.shape)}",
                step_id=step_id,
            )
        return {
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "value_range": [float(arr.min()), float(arr.max())],
        }

    if ext == ".mp4":
        vmeta = _inspect_video(path, error_code, step_id=step_id)
        return {
            "width": vmeta["width"],
            "height": vmeta["height"],
            "frame_count": vmeta["frame_count"],
            "value_range": [0, 255],
        }

    raise CastError(error_code, f"Unsupported mask file extension {ext!r}", step_id=step_id)


def _inspect_safetensors_header(path: Path, error_code: ErrorCode, step_id: str | None = None) -> dict[str, Any]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise CastError(error_code, f"Truncated safetensors file: {path.name}", step_id=step_id)
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or 8 + header_len > file_size:
            raise CastError(error_code, f"Corrupt safetensors header length in {path.name}", step_id=step_id)
        header_raw = f.read(header_len)
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CastError(error_code, f"Corrupt safetensors JSON header in {path.name}: {exc}", step_id=step_id) from exc

    if not isinstance(header, dict):
        raise CastError(error_code, f"Invalid safetensors header in {path.name}", step_id=step_id)

    data_size = file_size - 8 - header_len
    tensor_entries = [(k, v) for k, v in header.items() if k != "__metadata__"]
    if not tensor_entries:
        raise CastError(error_code, f"No tensors found inside {path.name}", step_id=step_id)

    for name, entry in tensor_entries:
        if not isinstance(entry, dict) or "dtype" not in entry or "shape" not in entry or "data_offsets" not in entry:
            raise CastError(error_code, f"Malformed tensor entry {name!r} in {path.name}", step_id=step_id)
        start, end = entry["data_offsets"]
        itemsize = _SAFETENSORS_ITEMSIZE.get(entry["dtype"])
        if itemsize is None:
            raise CastError(error_code, f"Unsupported safetensors dtype {entry['dtype']!r}", step_id=step_id)
        expected_bytes = math.prod(int(d) for d in entry["shape"]) * itemsize
        if start < 0 or end < start or end > data_size or (end - start) != expected_bytes:
            raise CastError(
                error_code,
                f"Truncated or mismatched byte range for tensor {name!r} in {path.name}",
                step_id=step_id,
            )

    _, primary = tensor_entries[0]
    return {
        "dtype": _SAFETENSORS_DTYPE_MAP.get(primary["dtype"], str(primary["dtype"]).lower()),
        "shape": [int(d) for d in primary["shape"]],
    }


def _inspect_tensor(path: Path, error_code: ErrorCode, step_id: str | None = None) -> dict[str, Any]:
    ext = path.suffix.lower()
    if ext == ".npy":
        try:
            arr = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise CastError(
                error_code,
                f"NumPy tensor decode failed for {path.name}: {exc}",
                step_id=step_id,
            ) from exc
        return {
            "dtype": str(arr.dtype),
            "shape": [int(d) for d in arr.shape],
        }
    if ext == ".safetensors":
        return _inspect_safetensors_header(path, error_code, step_id=step_id)
    raise CastError(error_code, f"Unsupported tensor file extension {ext!r}", step_id=step_id)


def _inspect_text(path: Path, error_code: ErrorCode, step_id: str | None = None) -> dict[str, Any]:
    try:
        content = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        raise CastError(
            error_code,
            f"Text UTF-8 decode failed for {path.name}: {exc}",
            step_id=step_id,
        ) from exc
    ext = path.suffix.lower()
    fmt = "srt" if ext == ".srt" else ("vtt" if ext == ".vtt" else "plain")
    if fmt == "vtt" and not content.lstrip().startswith("WEBVTT"):
        raise CastError(error_code, f"VTT subtitle file {path.name} must start with WEBVTT", step_id=step_id)
    return {
        "format": fmt,
        "char_count": len(content),
    }


def _inspect_json(path: Path, error_code: ErrorCode, step_id: str | None = None) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
        raise CastError(
            error_code,
            f"JSON decode failed for {path.name}: {exc}",
            step_id=step_id,
        ) from exc
    return {}


def _match_shape_constraint(actual: list[int], expected: list[int | None]) -> bool:
    if len(actual) != len(expected):
        return False
    for a, e in zip(actual, expected):
        if e is not None and int(a) != int(e):
            return False
    return True


def _validate_constraints(
    kind: ArtifactKind,
    metadata: dict[str, Any],
    constraints: dict[str, Any],
    *,
    error_code: ErrorCode,
    step_id: str | None = None,
) -> None:
    if not constraints:
        return
    if "dtype" in constraints and metadata.get("dtype") != constraints["dtype"]:
        raise CastError(
            error_code,
            f"Tensor dtype mismatch: expected {constraints['dtype']!r}, got {metadata.get('dtype')!r}",
            step_id=step_id,
        )
    if "shape" in constraints:
        actual_shape = metadata.get("shape")
        if not isinstance(actual_shape, list) or not _match_shape_constraint(actual_shape, constraints["shape"]):
            raise CastError(
                error_code,
                f"Tensor shape mismatch: expected {constraints['shape']}, got {actual_shape}",
                step_id=step_id,
            )
    if "axes" in constraints and metadata.get("axes") != constraints["axes"]:
        raise CastError(
            error_code,
            f"Tensor axes mismatch: expected {constraints['axes']}, got {metadata.get('axes')}",
            step_id=step_id,
        )
    if "representation" in constraints and metadata.get("representation") != constraints["representation"]:
        raise CastError(
            error_code,
            f"Tensor representation mismatch: expected {constraints['representation']!r}, "
            f"got {metadata.get('representation')!r}",
            step_id=step_id,
        )
    if "format" in constraints and metadata.get("format") != constraints["format"]:
        raise CastError(
            error_code,
            f"Text format mismatch: expected {constraints['format']!r}, got {metadata.get('format')!r}",
            step_id=step_id,
        )
    if "schema_id" in constraints and metadata.get("schema_id") != constraints["schema_id"]:
        raise CastError(
            error_code,
            f"JSON schema_id mismatch: expected {constraints['schema_id']!r}, got {metadata.get('schema_id')!r}",
            step_id=step_id,
        )
    if "channels" in constraints and metadata.get("channels") != constraints["channels"]:
        raise CastError(
            error_code,
            f"Channel count mismatch: expected {constraints['channels']}, got {metadata.get('channels')}",
            step_id=step_id,
        )
    if "color_space" in constraints and metadata.get("color_space") != constraints["color_space"]:
        raise CastError(
            error_code,
            f"Color space mismatch: expected {constraints['color_space']!r}, got {metadata.get('color_space')!r}",
            step_id=step_id,
        )
    if "value_range" in constraints and kind == ArtifactKind.MASK:
        declared_range = constraints["value_range"]
        actual_range = metadata.get("value_range")
        if (
            isinstance(declared_range, (list, tuple))
            and len(declared_range) == 2
            and isinstance(actual_range, (list, tuple))
            and len(actual_range) == 2
        ):
            if actual_range[0] < declared_range[0] or actual_range[1] > declared_range[1]:
                raise CastError(
                    error_code,
                    f"Mask values {actual_range} exceed declared range {declared_range}",
                    step_id=step_id,
                )


def inspect_and_validate_file(
    file_path: Path,
    kind: ArtifactKind | str,
    *,
    artifact_type: str | None = None,
    declared_metadata: dict[str, Any] | None = None,
    artifact_type_def: Any = None,
    extra_constraints: dict[str, Any] | None = None,
    error_code: ErrorCode = ErrorCode.INVALID_INPUT,
    step_id: str | None = None,
) -> dict[str, Any]:
    """Decode file, extract mechanical metadata, merge semantic declarations, and validate constraints."""
    kind_enum = ArtifactKind(kind) if not isinstance(kind, ArtifactKind) else kind
    path = Path(file_path)
    if not path.is_file():
        raise CastError(error_code, f"Artifact file does not exist: {path}", step_id=step_id)

    allowed_exts = _get_type_attr(artifact_type_def, "allowed_extensions") or DEFAULT_ALLOWED_EXTENSIONS[kind_enum]
    ext = path.suffix.lower()
    if ext not in {e.lower() for e in allowed_exts}:
        raise CastError(
            error_code,
            f"Unsupported extension {ext!r} for artifact type {artifact_type or kind_enum.value!r}; "
            f"allowed: {list(allowed_exts)}",
            step_id=step_id,
        )

    inspectors = {
        ArtifactKind.IMAGE: _inspect_image,
        ArtifactKind.VIDEO: _inspect_video,
        ArtifactKind.AUDIO: _inspect_audio,
        ArtifactKind.MASK: _inspect_mask,
        ArtifactKind.TENSOR: _inspect_tensor,
        ArtifactKind.TEXT: _inspect_text,
        ArtifactKind.JSON: _inspect_json,
    }
    extracted = inspectors[kind_enum](path, error_code, step_id=step_id)

    # Merge priority: subtype fixed semantic defaults -> caller declared metadata -> file-extracted ground truth
    # (for dtype/shape/dimensions, file-extracted truth wins and mismatches against declared are caught below).
    type_constraints = dict(_get_type_attr(artifact_type_def, "constraints") or {})
    merged_constraints = {**type_constraints, **(extra_constraints or {})}

    metadata: dict[str, Any] = {}
    for semantic_key in ("axes", "representation", "schema_id", "format"):
        if semantic_key in merged_constraints and merged_constraints[semantic_key] is not None:
            metadata[semantic_key] = merged_constraints[semantic_key]
    if declared_metadata:
        for k, v in declared_metadata.items():
            if v is not None:
                metadata[k] = v

    # Reject caller-declared dtype/shape contradicting actual tensor payload
    if kind_enum == ArtifactKind.TENSOR and declared_metadata:
        if "dtype" in declared_metadata and declared_metadata["dtype"] != extracted["dtype"]:
            raise CastError(
                error_code,
                f"Declared tensor dtype {declared_metadata['dtype']!r} does not match file dtype {extracted['dtype']!r}",
                step_id=step_id,
            )
        if "shape" in declared_metadata and not _match_shape_constraint(extracted["shape"], declared_metadata["shape"]):
            raise CastError(
                error_code,
                f"Declared tensor shape {declared_metadata['shape']} does not match file shape {extracted['shape']}",
                step_id=step_id,
            )

    metadata.update(extracted)

    required_keys = list(
        _get_type_attr(artifact_type_def, "required_metadata") or DEFAULT_REQUIRED_METADATA[kind_enum]
    )
    missing = [k for k in required_keys if k not in metadata or metadata[k] is None]
    if missing:
        raise CastError(
            error_code,
            f"Missing required metadata fields {missing} for {artifact_type or kind_enum.value!r}",
            step_id=step_id,
            hint="Provide semantic metadata (e.g. axes and representation for tensors) in request metadata or subtype constraints.",
        )

    if kind_enum == ArtifactKind.TENSOR:
        axes = metadata.get("axes")
        shape = metadata.get("shape")
        if not isinstance(axes, list) or not all(isinstance(a, str) and a for a in axes):
            raise CastError(error_code, "Tensor metadata 'axes' must be a non-empty list of strings", step_id=step_id)
        if len(axes) != len(shape):
            raise CastError(
                error_code,
                f"Tensor axes length ({len(axes)}) must match shape rank ({len(shape)})",
                step_id=step_id,
            )
        if not isinstance(metadata.get("representation"), str) or not metadata["representation"].strip():
            raise CastError(
                error_code,
                "Tensor metadata 'representation' must be a non-empty string",
                step_id=step_id,
            )

    _validate_constraints(
        kind_enum,
        metadata,
        merged_constraints,
        error_code=error_code,
        step_id=step_id,
    )
    return metadata


def verify_upload(
    file_path: Path,
    kind: ArtifactKind | str,
    *,
    artifact_type: str | None = None,
    declared_metadata: dict[str, Any] | None = None,
    artifact_type_def: Any = None,
) -> dict[str, Any]:
    """Validate an uploaded asset and return its complete metadata dictionary."""
    return inspect_and_validate_file(
        file_path,
        kind,
        artifact_type=artifact_type,
        declared_metadata=declared_metadata,
        artifact_type_def=artifact_type_def,
        error_code=ErrorCode.INVALID_INPUT,
    )


def _find_reference_media(
    target_kind: ArtifactKind,
    input_artifacts: dict[str, ArtifactRecord],
    verified_outputs: dict[str, VerifiedOutput] | None = None,
) -> dict[str, Any] | None:
    for art in input_artifacts.values():
        if art.kind == target_kind:
            return art.metadata
    if verified_outputs:
        for out in verified_outputs.values():
            if out.kind == target_kind:
                return out.metadata
    return None


def run_named_acceptance_validator(
    rule: str,
    *,
    port: str | None,
    verified_outputs: dict[str, VerifiedOutput],
    input_artifacts: dict[str, ArtifactRecord],
    effective_params: dict[str, Any],
    step_id: str,
) -> None:
    """Execute one built-in named acceptance validator against verified step outputs."""
    targets = [verified_outputs[port]] if port and port in verified_outputs else list(verified_outputs.values())

    if rule == "image_readable":
        image_outs = [o for o in targets if o.kind == ArtifactKind.IMAGE]
        if not image_outs:
            raise CastError(ErrorCode.INVALID_OUTPUT, "Rule 'image_readable' found no image output", step_id=step_id)
        for o in image_outs:
            if int(o.metadata.get("width", 0)) <= 0 or int(o.metadata.get("height", 0)) <= 0:
                raise CastError(ErrorCode.INVALID_OUTPUT, f"Image output {o.port!r} has invalid dimensions", step_id=step_id)
        return

    if rule == "image_scale_matches":
        image_outs = [o for o in targets if o.kind == ArtifactKind.IMAGE]
        if not image_outs:
            raise CastError(ErrorCode.INVALID_OUTPUT, "Rule 'image_scale_matches' found no image output", step_id=step_id)
        ref = _find_reference_media(ArtifactKind.IMAGE, input_artifacts)
        scale = effective_params.get("scale")
        for o in image_outs:
            out_w, out_h = int(o.metadata["width"]), int(o.metadata["height"])
            if ref is not None and scale is not None:
                exp_w = int(round(int(ref["width"]) * float(scale)))
                exp_h = int(round(int(ref["height"]) * float(scale)))
                if out_w != exp_w or out_h != exp_h:
                    raise CastError(
                        ErrorCode.INVALID_OUTPUT,
                        f"Output image {o.port!r} size {out_w}x{out_h} does not match expected "
                        f"scale {scale}x of {ref['width']}x{ref['height']} ({exp_w}x{exp_h})",
                        step_id=step_id,
                    )
            elif "width" in effective_params and "height" in effective_params:
                exp_w, exp_h = int(effective_params["width"]), int(effective_params["height"])
                if out_w != exp_w or out_h != exp_h:
                    raise CastError(
                        ErrorCode.INVALID_OUTPUT,
                        f"Output image {o.port!r} size {out_w}x{out_h} does not match requested {exp_w}x{exp_h}",
                        step_id=step_id,
                    )
        return

    if rule == "video_readable":
        vid_outs = [o for o in targets if o.kind == ArtifactKind.VIDEO]
        if not vid_outs:
            raise CastError(ErrorCode.INVALID_OUTPUT, "Rule 'video_readable' found no video output", step_id=step_id)
        for o in vid_outs:
            if (
                int(o.metadata.get("width", 0)) <= 0
                or int(o.metadata.get("height", 0)) <= 0
                or int(o.metadata.get("frame_count", 0)) <= 0
            ):
                raise CastError(ErrorCode.INVALID_OUTPUT, f"Video output {o.port!r} is unreadable", step_id=step_id)
        return

    if rule == "video_scale_matches":
        vid_outs = [o for o in targets if o.kind == ArtifactKind.VIDEO]
        if not vid_outs:
            raise CastError(ErrorCode.INVALID_OUTPUT, "Rule 'video_scale_matches' found no video output", step_id=step_id)
        ref = _find_reference_media(ArtifactKind.VIDEO, input_artifacts)
        scale = effective_params.get("scale")
        for o in vid_outs:
            if ref is not None and scale is not None:
                exp_w = int(round(int(ref["width"]) * float(scale)))
                exp_h = int(round(int(ref["height"]) * float(scale)))
                if int(o.metadata["width"]) != exp_w or int(o.metadata["height"]) != exp_h:
                    raise CastError(
                        ErrorCode.INVALID_OUTPUT,
                        f"Output video {o.port!r} size {o.metadata['width']}x{o.metadata['height']} "
                        f"does not match expected {exp_w}x{exp_h}",
                        step_id=step_id,
                    )
                in_fps = float(ref.get("fps") or 24.0)
                tolerance = (1.0 / max(in_fps, 1.0)) + 1e-3
                if abs(float(o.metadata["duration_sec"]) - float(ref["duration_sec"])) > tolerance:
                    raise CastError(
                        ErrorCode.INVALID_OUTPUT,
                        f"Output video {o.port!r} duration {o.metadata['duration_sec']}s deviates by more than one frame "
                        f"from input duration {ref['duration_sec']}s",
                        step_id=step_id,
                    )
        return

    if rule == "frame_count_preserved":
        vid_outs = [o for o in targets if o.kind == ArtifactKind.VIDEO]
        ref = _find_reference_media(ArtifactKind.VIDEO, input_artifacts)
        if not vid_outs or ref is None:
            raise CastError(
                ErrorCode.INVALID_OUTPUT,
                "Rule 'frame_count_preserved' requires both input and output video",
                step_id=step_id,
            )
        for o in vid_outs:
            if int(o.metadata["frame_count"]) != int(ref["frame_count"]):
                raise CastError(
                    ErrorCode.INVALID_OUTPUT,
                    f"Output video {o.port!r} frame_count {o.metadata['frame_count']} != input {ref['frame_count']}",
                    step_id=step_id,
                )
        return

    if rule == "mask_spatial_match":
        mask_outs = [o for o in targets if o.kind == ArtifactKind.MASK]
        if not mask_outs:
            raise CastError(ErrorCode.INVALID_OUTPUT, "Rule 'mask_spatial_match' found no mask output", step_id=step_id)
        ref = _find_reference_media(ArtifactKind.VIDEO, input_artifacts, verified_outputs) or _find_reference_media(
            ArtifactKind.IMAGE, input_artifacts, verified_outputs
        )
        if ref is None:
            raise CastError(
                ErrorCode.INVALID_OUTPUT,
                "Rule 'mask_spatial_match' requires a paired image or video reference",
                step_id=step_id,
            )
        for o in mask_outs:
            if int(o.metadata["width"]) != int(ref["width"]) or int(o.metadata["height"]) != int(ref["height"]):
                raise CastError(
                    ErrorCode.INVALID_OUTPUT,
                    f"Mask {o.port!r} spatial dimensions {o.metadata['width']}x{o.metadata['height']} "
                    f"do not match paired media {ref['width']}x{ref['height']}",
                    step_id=step_id,
                )
            if "frame_count" in ref and int(o.metadata["frame_count"]) != int(ref["frame_count"]):
                raise CastError(
                    ErrorCode.INVALID_OUTPUT,
                    f"Mask {o.port!r} frame_count {o.metadata['frame_count']} != paired video {ref['frame_count']}",
                    step_id=step_id,
                )
        return

    raise CastError(
        ErrorCode.INVALID_OUTPUT,
        f"Unknown built-in acceptance validator {rule!r}",
        step_id=step_id,
    )


def _resolve_port_type_info(
    spec: dict[str, Any],
    artifact_types: dict[str, Any] | None,
) -> tuple[ArtifactKind, str, Any, dict[str, Any]]:
    artifact_type = str(spec.get("artifact_type") or spec.get("kind") or "image")
    type_def = (artifact_types or {}).get(artifact_type)
    kind_raw = _get_type_attr(type_def, "kind") or spec.get("kind") or artifact_type
    kind = ArtifactKind(kind_raw)
    constraints = dict(spec.get("constraints") or {})
    for k in ("dtype", "shape", "axes", "representation", "format", "schema_id", "value_range", "channels", "color_space"):
        if k in spec and spec[k] is not None and k not in constraints:
            constraints[k] = spec[k]
    return kind, artifact_type, type_def, constraints


def _infer_expected_image_scale(step: FrozenStep, port_spec: dict[str, Any]) -> float:
    explicit = port_spec.get("expected_scale") or step.effective_params.get("scale")
    if isinstance(explicit, (int, float)) and explicit > 0:
        return float(explicit)
    return 1.0


def _verify_target_image_dimensions(
    step: FrozenStep,
    verified_outputs: dict[str, VerifiedOutput],
    input_artifacts: dict[str, ArtifactRecord],
) -> None:
    """Verify generated image outputs match explicit port expected dimensions or requested width/height."""
    for port_name, out in verified_outputs.items():
        if out.kind != ArtifactKind.IMAGE:
            continue
        port_spec = step.output_specs.get(port_name) or {}
        exp_w_spec = port_spec.get("expected_width")
        exp_h_spec = port_spec.get("expected_height")
        if isinstance(exp_w_spec, int) and exp_w_spec > 0 and isinstance(exp_h_spec, int) and exp_h_spec > 0:
            out_w = int(out.metadata["width"])
            out_h = int(out.metadata["height"])
            if out_w != exp_w_spec or out_h != exp_h_spec:
                raise CastError(
                    ErrorCode.INVALID_OUTPUT,
                    f"Output image {port_name!r} dimensions {out_w}x{out_h} do not match expected "
                    f"{exp_w_spec}x{exp_h_spec}",
                    step_id=step.step_id,
                )

    if _find_reference_media(ArtifactKind.IMAGE, input_artifacts) is not None:
        return
    req_w = step.effective_params.get("width")
    req_h = step.effective_params.get("height")
    if not (
        isinstance(req_w, (int, float))
        and not isinstance(req_w, bool)
        and req_w > 0
        and isinstance(req_h, (int, float))
        and not isinstance(req_h, bool)
        and req_h > 0
    ):
        return

    for port_name, out in verified_outputs.items():
        if out.kind != ArtifactKind.IMAGE:
            continue
        port_spec = step.output_specs.get(port_name) or {}
        if isinstance(port_spec.get("expected_width"), int) and isinstance(port_spec.get("expected_height"), int):
            continue
        scale = _infer_expected_image_scale(step, port_spec)
        exp_w = int(round(float(req_w) * scale))
        exp_h = int(round(float(req_h) * scale))
        out_w = int(out.metadata["width"])
        out_h = int(out.metadata["height"])
        if out_w != exp_w or out_h != exp_h:
            raise CastError(
                ErrorCode.INVALID_OUTPUT,
                f"Output image {port_name!r} dimensions {out_w}x{out_h} do not match expected "
                f"{exp_w}x{exp_h} (requested {int(req_w)}x{int(req_h)}, scale={scale:g}x)",
                step_id=step.step_id,
            )


def verify_step_outputs(
    step: FrozenStep,
    candidate_outputs: dict[str, str | Path],
    input_artifacts: dict[str, ArtifactRecord],
    *,
    artifact_types: dict[str, Any] | None = None,
) -> dict[str, VerifiedOutput]:
    """Atomically verify all declared output ports of a step before read-only publish."""
    if not step.output_specs:
        raise CastError(
            ErrorCode.INVALID_OUTPUT,
            f"Step {step.step_id!r} has no declared output_specs",
            step_id=step.step_id,
        )

    verified: dict[str, VerifiedOutput] = {}
    port_rules: list[tuple[str | None, str]] = []

    for port_name, spec in step.output_specs.items():
        if step.output_delivery.get(port_name) == "in_process":
            continue
        if port_name not in candidate_outputs:
            raise CastError(
                ErrorCode.INVALID_OUTPUT,
                f"Step {step.step_id!r} missing required output port {port_name!r}",
                step_id=step.step_id,
            )
        file_path = Path(candidate_outputs[port_name])
        kind, artifact_type, type_def, extra_constraints = _resolve_port_type_info(spec, artifact_types)
        metadata = inspect_and_validate_file(
            file_path,
            kind,
            artifact_type=artifact_type,
            artifact_type_def=type_def,
            extra_constraints=extra_constraints,
            error_code=ErrorCode.INVALID_OUTPUT,
            step_id=step.step_id,
        )
        digest = sha256_file(file_path)
        size_bytes = file_path.stat().st_size
        verified[port_name] = VerifiedOutput(
            port=port_name,
            kind=kind,
            artifact_type=artifact_type,
            path=file_path,
            sha256=digest,
            size_bytes=size_bytes,
            metadata=metadata,
        )
        for rule in spec.get("acceptance_rules") or spec.get("validators") or []:
            port_rules.append((port_name, str(rule)))

    if not verified:
        return verified

    # Collect step-level acceptance rules from acceptance_spec
    acc_rules = step.acceptance_spec.get("rules") or step.acceptance_spec.get("acceptance_rules") or []
    for rule in acc_rules:
        port_rules.append((None, str(rule)))
    per_port_acc = step.acceptance_spec.get("ports") or {}
    if isinstance(per_port_acc, dict):
        for p_name, rules in per_port_acc.items():
            if isinstance(rules, list):
                for rule in rules:
                    port_rules.append((str(p_name), str(rule)))

    seen: set[tuple[str | None, str]] = set()
    for port_name, rule in port_rules:
        key = (port_name, rule)
        if key in seen:
            continue
        seen.add(key)
        run_named_acceptance_validator(
            rule,
            port=port_name,
            verified_outputs=verified,
            input_artifacts=input_artifacts,
            effective_params=step.effective_params,
            step_id=step.step_id,
        )

    _verify_target_image_dimensions(step, verified, input_artifacts)
    return verified


def verify_cached_outputs(
    step: FrozenStep,
    cached_artifacts: dict[str, ArtifactRecord],
    artifacts_dir: Path,
    input_artifacts: dict[str, ArtifactRecord],
    *,
    artifact_types: dict[str, Any] | None = None,
) -> bool:
    """Verify every cached output file exists, matches sha256, and passes current acceptance rules."""
    if not step.output_specs:
        return False
    candidate_paths: dict[str, Path] = {}
    for port_name in step.output_specs:
        art = cached_artifacts.get(port_name)
        if art is None:
            return False
        physical = Path(art.file_path)
        if not physical.is_absolute():
            physical = artifacts_dir / physical
        if not physical.is_file():
            return False
        try:
            if sha256_file(physical) != art.sha256:
                return False
        except OSError:
            return False
        candidate_paths[port_name] = physical

    try:
        verify_step_outputs(
            step,
            candidate_paths,
            input_artifacts,
            artifact_types=artifact_types,
        )
    except CastError:
        return False
    return True


def check_port_compatibility(
    artifact: ArtifactRecord,
    target_spec: dict[str, Any],
    *,
    artifact_types: dict[str, Any] | None = None,
) -> None:
    """Verify an existing artifact satisfies downstream port type and compatibility constraints."""
    exp_kind, _, type_def, extra_constraints = _resolve_port_type_info(target_spec, artifact_types)
    if artifact.kind != exp_kind:
        raise CastError(
            ErrorCode.INVALID_INPUT,
            f"Incompatible artifact kind: expected {exp_kind.value!r}, got {artifact.kind.value!r}",
        )
    type_constraints = dict(_get_type_attr(type_def, "constraints") or {})
    merged_constraints = {**type_constraints, **extra_constraints}
    _validate_constraints(
        artifact.kind,
        artifact.metadata,
        merged_constraints,
        error_code=ErrorCode.INVALID_INPUT,
    )


def extract_cache_semantic_metadata(kind: ArtifactKind, metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep only computation-relevant semantic metadata for step_cache key hashing."""
    keys_by_kind: dict[ArtifactKind, tuple[str, ...]] = {
        ArtifactKind.IMAGE: ("width", "height", "channels", "color_space"),
        ArtifactKind.VIDEO: ("width", "height", "fps", "frame_count", "codec", "has_audio"),
        ArtifactKind.AUDIO: ("sample_rate", "channels", "codec"),
        ArtifactKind.MASK: ("width", "height", "frame_count", "value_range"),
        ArtifactKind.TENSOR: ("dtype", "shape", "axes", "representation"),
        ArtifactKind.TEXT: ("format",),
        ArtifactKind.JSON: ("schema_id",),
    }
    return {k: metadata[k] for k in keys_by_kind.get(kind, ()) if k in metadata}
