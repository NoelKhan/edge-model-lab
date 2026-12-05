"""Hugging Face Hub client: search and model details, with an on-disk cache."""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
from urllib.parse import quote, urlencode

from .paths import data_dir

BASE = "https://huggingface.co"
Transport = Callable[[str], Any]


class HubError(Exception):
    pass


@dataclass
class FileInfo:
    name: str
    size: Optional[int]
    fmt: str
    quant: Optional[str]


@dataclass
class ModelInfo:
    repo_id: str
    pipeline_tag: Optional[str]
    license: Optional[str]
    gated: bool
    downloads: int
    last_modified: Optional[str]
    params: Optional[int]
    files: List[FileInfo] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


_QUANT = re.compile(
    r"(?<![A-Za-z0-9])(IQ\d_[A-Z]+|Q\d_K_[SML]|Q\d_K|Q\d_\d|BF16|FP16|F16|F32)(?![A-Za-z0-9])", re.IGNORECASE
)
_ONNX_QUANT = {
    "fp16": "F16",
    "int8": "INT8",
    "uint8": "UINT8",
    "quantized": "INT8",
    "q4": "Q4",
    "q4f16": "Q4F16",
    "bnb4": "BNB4",
}
_ONNX_DATA = re.compile(r"^(.*\.onnx)(?:_data|\.data)(?:_\d+)?$", re.IGNORECASE)
_SPLIT = re.compile(r"-\d{5}-of-\d{5}(?=\.gguf$)")


def ollama_pullable(name: str) -> bool:
    """False for GGUF files whose precision is spelled `fp16`: Hugging Face's Ollama endpoint
    refuses `fp16` as a tag and `F16` doesn't match the file, so there is no `hf.co/` ref for them."""
    m = _QUANT.search(_SPLIT.sub("", name).rsplit("/", 1)[-1])
    return not (m and m.group(1).upper() == "FP16")


def classify_file(name: str, repo_tags: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """(format, quant) for a repo file, or (None, None) if it isn't a model file we use."""
    lower = name.lower()
    if lower.endswith(".gguf"):
        m = _QUANT.search(_SPLIT.sub("", name).rsplit("/", 1)[-1])
        q = m.group(1).upper() if m else None
        if q == "FP16":
            q = "F16"
        return "gguf", q
    if lower.endswith(".onnx"):
        stem = lower.rsplit("/", 1)[-1][: -len(".onnx")]
        suffix = stem.rsplit("_", 1)[-1] if "_" in stem else ""
        return "onnx", _ONNX_QUANT.get(suffix)
    if lower.endswith(".tflite"):
        return "tflite", None
    if lower.endswith(".safetensors") and "mlx" in repo_tags:
        return "mlx", None
    return None, None


def build_files(siblings: List[dict], repo_tags: List[str]) -> List[FileInfo]:
    """FileInfo per usable file. Split GGUF parts are summed into one entry;
    MLX safetensors shards are summed into one entry per folder."""
    out: dict = {}
    order: list = []
    external: dict = {}
    for s in siblings:
        m = _ONNX_DATA.match(s.get("rfilename", ""))
        if m:
            size = s.get("size")
            prev = external.get(m.group(1), 0)
            external[m.group(1)] = None if prev is None or size is None else prev + size
    for s in siblings:
        name = s.get("rfilename", "")
        fmt, quant = classify_file(name, repo_tags)
        if fmt is None:
            continue
        size = s.get("size")
        if fmt == "gguf":
            key = ("gguf", _SPLIT.sub("", name))
        elif fmt == "mlx":
            key = ("mlx", name.rsplit("/", 1)[0] if "/" in name else "")
        else:
            key = (fmt, name)
        if key in out:
            f = out[key]
            f.size = None if f.size is None or size is None else f.size + size
        else:
            out[key] = FileInfo(name=key[1] if fmt == "gguf" else name, size=size, fmt=fmt, quant=quant)
            order.append(key)
    for key, f in out.items():
        if f.fmt == "onnx" and f.name in external:
            extra = external[f.name]
            f.size = None if f.size is None or extra is None else f.size + extra
    return [out[k] for k in order]


def _license(d: dict) -> Optional[str]:
    card = d.get("cardData") or {}
    lic = card.get("license")
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    if not lic:
        for t in d.get("tags", []):
            if t.startswith("license:"):
                return t.split(":", 1)[1]
    return lic


def parse_detail(d: dict) -> ModelInfo:
    tags = list(d.get("tags") or [])
    params = (d.get("gguf") or {}).get("total") or (d.get("safetensors") or {}).get("total")
    return ModelInfo(
        repo_id=d["id"],
        pipeline_tag=d.get("pipeline_tag"),
        license=_license(d),
        gated=bool(d.get("gated")),
        downloads=int(d.get("downloads") or 0),
        last_modified=d.get("lastModified"),
        params=int(params) if params else None,
        files=build_files(d.get("siblings") or [], tags),
        tags=tags,
    )


def urllib_transport(url: str, timeout: float = 20.0) -> Any:
    if not url.startswith(("https://", "http://")):
        raise HubError("only http(s) Hub URLs are allowed, got %r" % url)
    req = urllib.request.Request(url, headers={"User-Agent": "edge-model-lab"})
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310 - scheme checked above
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt == 1:
                time.sleep(2)
                continue
            raise HubError("HF Hub returned %s for %s" % (e.code, url)) from e
        except (http.client.HTTPException, ValueError) as e:
            # truncated or garbled body: retry once, then give up
            if attempt == 1:
                time.sleep(1)
                continue
            raise HubError("HF Hub sent a broken response for %s: %r" % (url, e)) from e
        except (urllib.error.URLError, OSError) as e:
            raise HubError("HF Hub unreachable: %s" % e) from e
    raise HubError("HF Hub rate limit (429) for %s" % url)


class Hub:
    def __init__(
        self,
        transport: Optional[Transport] = None,
        cache_dir: Optional[Path] = None,
        ttl: float = 86400,
        refresh: bool = False,
        base: str = BASE,
    ):
        self.transport = transport or urllib_transport
        self.cache_dir = Path(cache_dir) if cache_dir else data_dir() / "hf-cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl
        self.refresh = refresh
        self.base = base
        self.stale_note: Optional[str] = None

    def _get(self, url: str) -> Any:
        path = self.cache_dir / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        cached = None
        if path.exists():
            try:
                cached = json.loads(path.read_text())
            except ValueError:
                cached = None
            if not (
                isinstance(cached, dict) and isinstance(cached.get("fetched_at"), (int, float)) and "data" in cached
            ):
                cached = None
        if cached and not self.refresh and time.time() - cached["fetched_at"] < self.ttl:
            return cached["data"]
        try:
            data = self.transport(url)
        except HubError:
            if cached:
                when = datetime.fromtimestamp(cached["fetched_at"], timezone.utc)
                self.stale_note = "HF Hub unreachable; using results cached at %s UTC" % (
                    when.strftime("%Y-%m-%d %H:%M")
                )
                return cached["data"]
            raise
        path.write_text(json.dumps({"fetched_at": time.time(), "url": url, "data": data}))
        return data

    def search(
        self, pipeline_tag: Optional[str], fmt: Optional[str], term: Optional[str], limit: int = 40
    ) -> List[dict]:
        q = {"sort": "downloads", "limit": str(limit)}
        if pipeline_tag:
            q["pipeline_tag"] = pipeline_tag
        if fmt:
            q["filter"] = fmt
        if term:
            q["search"] = term
        return list(self._get("%s/api/models?%s" % (self.base, urlencode(sorted(q.items())))))

    def detail(self, repo_id: str) -> ModelInfo:
        return parse_detail(self._get("%s/api/models/%s?blobs=true" % (self.base, quote(repo_id, safe="/"))))
