"""Run a prompt suite against an Ollama model and measure it."""

from __future__ import annotations

import re
import statistics
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, List, Optional, Tuple

from .ollama import Client, OllamaError
from .suites import Suite, score_response

OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 2048}
MIB = 1024**2


@dataclass
class PromptResult:
    prompt_id: str
    ttft_ms: Optional[float]
    tok_s: float
    eval_count: int
    response: str
    score: float
    failed: List[str] = field(default_factory=list)


@dataclass
class RunResult:
    model: str
    device: str
    suite: str
    suite_hash: str
    results: List[PromptResult]
    tok_s_median: float
    ttft_ms_median: Optional[float]
    peak_ram_mb: Optional[float]
    score: float
    ollama_version: Optional[str]
    hf_repo: Optional[str]
    quant: Optional[str]
    started_at: str
    size_bytes: Optional[int] = None  # size on disk, when known (set by the quant sweep)


def hf_repo_from_model(name: str) -> Tuple[Optional[str], Optional[str]]:
    """`hf.co/org/repo:Q4_K_M` -> ("org/repo", "Q4_K_M"); other names -> (None, None)."""
    m = re.match(r"^(?:hf\.co|huggingface\.co)/([^/:]+/[^/:]+)(?::(.+))?$", name)
    if not m:
        return None, None
    return m.group(1), m.group(2)


class _PeakRam:
    """Polls /api/ps in the background; keeps the largest size seen for the model."""

    def __init__(self, client: Client, model: str, interval: float):
        self.client, self.model, self.interval = client, model, interval
        names = {model} if ":" in model else {model, model + ":latest"}
        self.names = {n.lower() for n in names}
        self.peak: Optional[int] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def sample(self):
        try:
            for m in self.client.ps():
                if self.names & {str(m.get("name")).lower(), str(m.get("model")).lower()}:
                    size = int(m.get("size") or 0)
                    self.peak = size if self.peak is None else max(self.peak, size)
        except (OllamaError, ValueError, TypeError):
            pass

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)
        self.sample()


def _one(client: Client, model: str, prompt, clock: Callable[[], float]) -> PromptResult:
    start = clock()
    ttft = None
    parts: List[str] = []
    final: dict = {}
    for chunk in client.generate(model, prompt.prompt, system=prompt.system, options=OPTIONS, stream=True, timeout=600):
        if chunk.get("error"):
            raise OllamaError("Ollama error during %s: %s" % (prompt.id, chunk["error"]))
        text = chunk.get("response") or ""
        if text and ttft is None:
            ttft = (clock() - start) * 1000
        parts.append(text)
        if chunk.get("done"):
            final = chunk
    if not final:
        raise OllamaError("stream for %s ended early (no done message)" % prompt.id)
    eval_count = int(final.get("eval_count") or 0)
    eval_ns = final.get("eval_duration") or 0
    tok_s = eval_count / (eval_ns / 1e9) if eval_ns else 0.0
    response = "".join(parts)
    score, failed = score_response(response, prompt.checks)
    return PromptResult(prompt.id, ttft, tok_s, eval_count, response, score, failed)


def run(
    client: Client,
    model: str,
    suite: Suite,
    device_id: str = "mac-m4-24gb",
    repeats: int = 1,
    cold: bool = False,
    hf_repo: Optional[str] = None,
    clock: Callable[[], float] = time.monotonic,
    poll_interval: float = 0.5,
    progress: Optional[Callable[[PromptResult], None]] = None,
) -> RunResult:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    repo, quant = hf_repo_from_model(model)
    try:
        version = client.version()
    except OllamaError:
        version = None
    if not cold:
        client.generate(model, "Reply with OK.", options=OPTIONS, stream=False, timeout=600)
    results: List[PromptResult] = []
    with _PeakRam(client, model, poll_interval) as ram:
        for _ in range(max(1, repeats)):
            for p in suite.prompts:
                r = _one(client, model, p, clock)
                results.append(r)
                if progress:
                    progress(r)
    ttfts = [r.ttft_ms for r in results if r.ttft_ms is not None]
    return RunResult(
        model=model,
        device=device_id,
        suite=suite.name,
        suite_hash=suite.hash,
        results=results,
        tok_s_median=statistics.median(r.tok_s for r in results),
        ttft_ms_median=statistics.median(ttfts) if ttfts else None,
        peak_ram_mb=round(ram.peak / MIB, 1) if ram.peak else None,
        score=round(sum(r.score for r in results) / len(results), 3),
        ollama_version=version,
        hf_repo=hf_repo or repo,
        quant=quant,
        started_at=started,
    )
