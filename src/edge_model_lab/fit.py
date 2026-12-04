"""Will a model file fit on a device? Estimates from real file sizes only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .devices import GIB, Device
from .hub import FileInfo, ModelInfo

FILE_FACTOR = 1.1
KV_BYTES_PER_BILLION = 0.1 * GIB  # KV cache at 2k context, per 1B params


@dataclass
class FitResult:
    file: FileInfo
    est_bytes: int
    headroom: float  # 1 - est/budget, in (0, 1]


def gb(n: float) -> str:
    return "%.1f GB" % (n / GIB)


def estimate_bytes(file: FileInfo, params: Optional[int], device: Device) -> int:
    if file.size is None:
        raise ValueError("file size unknown")
    est = file.size * FILE_FACTOR
    if file.fmt != "tflite":
        est += device.overhead_bytes
        if params:
            est += KV_BYTES_PER_BILLION * params / 1e9
    return int(round(est))


def _candidates(info: ModelInfo, device: Device):
    return [f for f in info.files if f.fmt in device.formats and f.size is not None]


def best_file(info: ModelInfo, device: Device) -> Optional[FitResult]:
    """Preferred quant if it fits, else the largest file that fits (best quality)."""
    fitting = []
    for f in _candidates(info, device):
        est = estimate_bytes(f, info.params, device)
        if est <= device.budget_bytes:
            fitting.append(FitResult(f, est, 1 - est / device.budget_bytes))
    if not fitting:
        return None
    preferred = [r for r in fitting if device.prefer_quant and r.file.quant == device.prefer_quant]
    pool = preferred or fitting
    return max(pool, key=lambda r: r.est_bytes)


def reject_reason(info: ModelInfo, device: Device) -> Optional[str]:
    """Why this model can't go on this device, or None if a file fits."""
    if device.allowed_tags is not None and info.pipeline_tag not in device.allowed_tags:
        return "%s models don't run on %s" % (info.pipeline_tag or "untagged", device.id)
    in_format = [f for f in info.files if f.fmt in device.formats]
    if not in_format:
        return "no %s files" % "/".join(device.formats)
    sized = [f for f in in_format if f.size is not None]
    if not sized:
        return "file sizes unknown"
    if best_file(info, device) is None:
        smallest = min(estimate_bytes(f, info.params, device) for f in sized)
        return "smallest file needs %s, budget %s" % (gb(smallest), gb(device.budget_bytes))
    return None
