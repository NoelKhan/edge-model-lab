"""Score fitting candidates and explain why, from Hub facts and measured results."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable, List, Optional, Set, Tuple

from . import fit
from .devices import Device
from .hub import ModelInfo
from .jobs import SearchPlan

W_HEADROOM, W_POPULARITY, W_RECENCY, W_TASK, W_QUANT, W_MEASURED = 25, 20, 10, 25, 10, 10
OVERSIZE_PENALTY = 15
GOOD_MEASURED_SCORE = 0.6

DEFAULT_LICENSES = {
    "apache-2.0",
    "mit",
    "bsd",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "llama3",
    "llama3.1",
    "llama3.2",
    "llama3.3",
    "gemma",
}


@dataclass
class Candidate:
    info: ModelInfo
    fit: fit.FitResult
    score: float
    reasons: List[str] = field(default_factory=list)
    measured: Optional[dict] = None
    summary: Optional[str] = None

    @property
    def ollama_ref(self) -> Optional[str]:
        if self.fit.file.fmt == "gguf" and self.fit.file.quant:
            return "hf.co/%s:%s" % (self.info.repo_id, self.fit.file.quant)
        return None


def license_ok(lic: Optional[str], allowed: Optional[Set[str]]) -> bool:
    if allowed is None:
        return True
    if not lic:
        return False
    lic = lic.lower()
    return lic in allowed or lic.startswith("bsd-") and "bsd" in allowed


def _downloads(n: int) -> str:
    if n >= 1_000_000:
        return "%.1fM downloads" % (n / 1e6)
    if n >= 1000:
        return "%dk downloads" % (n // 1000)
    return "%d downloads" % n


def _age_days(last_modified: Optional[str], now: datetime) -> Optional[float]:
    if not last_modified:
        return None
    try:
        dt = datetime.strptime(last_modified[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return (now - dt).total_seconds() / 86400


def _params(n: Optional[int]) -> str:
    if not n:
        return "?"
    return "%.1fB" % (n / 1e9) if n >= 1e9 else "%dM" % round(n / 1e6)


def score(
    info: ModelInfo,
    fitres: fit.FitResult,
    plan: SearchPlan,
    device: Device,
    measured: Optional[dict] = None,
    now: Optional[datetime] = None,
) -> Tuple[float, List[str]]:
    now = now or datetime.now(timezone.utc)
    reasons = []
    f = fitres.file
    s = W_HEADROOM * max(0.0, min(1.0, fitres.headroom))
    label = f.quant or f.fmt
    reasons.append(
        "%s is %s, uses ~%s of %s" % (label, fit.gb(f.size or 0), fit.gb(fitres.est_bytes), fit.gb(device.budget_bytes))
    )
    s += W_POPULARITY * min(1.0, math.log10(info.downloads + 1) / 6)
    reasons.append("%s, %s" % (info.license or "no licence", _downloads(info.downloads)))
    age = _age_days(info.last_modified, now)
    if age is not None:
        s += W_RECENCY * max(0.0, 1 - age / 730)
    if plan.pipeline_tags and info.pipeline_tag == plan.pipeline_tags[0]:
        s += W_TASK
        reasons.append("task match: %s" % info.pipeline_tag)
    elif info.pipeline_tag in plan.pipeline_tags:
        s += W_TASK * 0.6
        reasons.append("related task: %s" % info.pipeline_tag)
    if device.prefer_quant and f.quant == device.prefer_quant:
        s += W_QUANT
    elif f.quant and re.match(r"(I?Q[456])", f.quant):
        s += W_QUANT * 0.6
    elif not f.quant:
        s += W_QUANT * 0.5
    limit = min(x for x in (plan.max_params_hint, device.max_params, float("inf")) if x)
    if info.params and info.params > limit:
        s -= OVERSIZE_PENALTY
        reasons.append("%s params, larger than the %s asked for" % (_params(info.params), _params(int(limit))))
    if measured:
        good = (measured.get("score") or 0) >= GOOD_MEASURED_SCORE
        s += W_MEASURED if good else W_MEASURED * 0.3
        reasons.append(
            "benched: %d tok/s, score %.2f" % (round(measured.get("tok_s") or 0), measured.get("score") or 0)
        )
    return round(s, 1), reasons


def rank(
    infos: Iterable[ModelInfo],
    plan: SearchPlan,
    device: Device,
    measured_lookup: Callable[[str], Optional[dict]] = lambda repo: None,
    licenses: Optional[Set[str]] = DEFAULT_LICENSES,
    allow_gated: bool = False,
    now: Optional[datetime] = None,
) -> Tuple[List[Candidate], List[Tuple[str, str]]]:
    kept: List[Candidate] = []
    rejected: List[Tuple[str, str]] = []
    for info in infos:
        if info.gated and not allow_gated:
            rejected.append((info.repo_id, "gated (needs an access request)"))
            continue
        if not license_ok(info.license, licenses):
            rejected.append((info.repo_id, "licence %s not allowed" % (info.license or "unknown")))
            continue
        why = fit.reject_reason(info, device)
        if why:
            rejected.append((info.repo_id, why))
            continue
        fr = fit.best_file(info, device)
        measured = measured_lookup(info.repo_id)
        sc, reasons = score(info, fr, plan, device, measured, now)
        kept.append(Candidate(info, fr, sc, reasons, measured))
    kept.sort(key=lambda c: (c.score, c.measured is not None, c.info.downloads), reverse=True)
    return kept, rejected
