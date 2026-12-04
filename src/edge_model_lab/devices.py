"""Device profiles: how much memory a model may use and which formats run."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

from .paths import PROJECT_ROOT

GIB = 1024**3
MIB = 1024**2

TINYML_TAGS = (
    "audio-classification",
    "image-classification",
    "object-detection",
    "keyword-spotting",
    "tabular-classification",
)


class UnknownDevice(KeyError):
    pass


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    budget_bytes: int
    formats: Tuple[str, ...]
    overhead_bytes: int = int(0.4 * GIB)
    prefer_quant: Optional[str] = None
    max_params: Optional[int] = None
    allowed_tags: Optional[Tuple[str, ...]] = None  # None = any pipeline tag
    notes: str = ""


BUILTIN = (
    Device(
        "mac-m4-24gb",
        "Mac M4, 24 GB unified memory",
        16 * GIB,
        ("gguf", "mlx", "onnx"),
        prefer_quant="Q4_K_M",
        max_params=14_000_000_000,
        notes="macOS keeps about a third of unified memory; bench target",
    ),
    Device(
        "pi5-8gb",
        "Raspberry Pi 5, 8 GB",
        6 * GIB,
        ("gguf", "onnx", "tflite"),
        prefer_quant="Q4_K_M",
        max_params=8_000_000_000,
        notes="CPU only",
    ),
    Device(
        "pi5-4gb",
        "Raspberry Pi 5, 4 GB",
        int(2.5 * GIB),
        ("gguf", "onnx", "tflite"),
        prefer_quant="Q4_K_M",
        max_params=3_000_000_000,
        notes="CPU only",
    ),
    Device(
        "esp32-s3-8mb",
        "ESP32-S3, 8 MB PSRAM",
        4 * MIB,
        ("tflite",),
        overhead_bytes=0,
        allowed_tags=TINYML_TAGS,
        notes="TinyML only: weights in flash (4 MB), tensor arena in 8 MB PSRAM",
    ),
)


def _from_json(d: dict, base: Optional[Device]) -> Device:
    fields = {}
    if "budget_gb" in d:
        fields["budget_bytes"] = int(d["budget_gb"] * GIB)
    if "budget_mb" in d:
        fields["budget_bytes"] = int(d["budget_mb"] * MIB)
    if "overhead_gb" in d:
        fields["overhead_bytes"] = int(d["overhead_gb"] * GIB)
    for key in ("name", "prefer_quant", "max_params", "notes"):
        if key in d:
            fields[key] = d[key]
    for key in ("formats", "allowed_tags"):
        if key in d:
            fields[key] = tuple(d[key]) if d[key] is not None else None
    if base is not None:
        return replace(base, **fields)
    fields.setdefault("name", d["id"])
    if "budget_bytes" not in fields or "formats" not in fields:
        raise ValueError("device %s needs budget_gb/budget_mb and formats" % d["id"])
    return Device(id=d["id"], **fields)


def load(extra_dir: Optional[Path] = None) -> Dict[str, Device]:
    """Built-in profiles, overridden or extended by devices/*.json."""
    out = {d.id: d for d in BUILTIN}
    folder = Path(extra_dir) if extra_dir is not None else PROJECT_ROOT / "devices"
    if folder.is_dir():
        for f in sorted(folder.glob("*.json")):
            d = json.loads(f.read_text())
            out[d["id"]] = _from_json(d, out.get(d["id"]))
    return out


def get(device_id: str, extra_dir: Optional[Path] = None) -> Device:
    all_ = load(extra_dir)
    if device_id not in all_:
        raise UnknownDevice("unknown device %r; known: %s" % (device_id, ", ".join(sorted(all_))))
    return all_[device_id]
