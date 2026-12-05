"""Quantisation Lab: bench one model at several quantisations and compare quality with memory."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, List, Optional

from . import bench
from .leaderboard import Store
from .ollama import Client, OllamaError
from .suites import Suite

DEFAULT_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_QUANTS = "F16=fp16,Q8_0,Q5_K_M,Q4_K_M,Q3_K_M"


class SweepError(Exception):
    pass


@dataclass(frozen=True)
class Quant:
    label: str  # what the report shows, e.g. F16
    tag: str  # the Ollama tag in hf.co/<repo>:<tag>, e.g. fp16


@dataclass
class SweepOutcome:
    quant: Quant
    run_id: Optional[int]
    error: Optional[str]


def parse_quants(spec: str) -> List[Quant]:
    """`F16=fp16,Q8_0` -> [Quant("F16", "fp16"), Quant("Q8_0", "Q8_0")]."""
    out: List[Quant] = []
    for item in (spec or "").split(","):
        label, _, tag = (x.strip() for x in item.partition("="))
        if not label or ("=" in item and not tag):
            raise ValueError("bad quant %r in %r (use LABEL or LABEL=TAG, comma separated)" % (item.strip(), spec))
        if label in [q.label for q in out]:
            raise ValueError("quant %s is listed twice" % label)
        out.append(Quant(label, tag or label))
    return out


def model_name(repo: str, quant: Quant) -> str:
    return "hf.co/%s:%s" % (repo, quant.tag)


def sweep_id(repo: str, now: datetime) -> str:
    short = re.sub(r"[^a-z0-9.]+", "-", repo.split("/")[-1].lower()).strip("-")
    return "%s-%s" % (now.strftime("%Y%m%d-%H%M%S"), short)


def _installed(names: List[str], model: str) -> bool:
    # Ollama may normalise case in tag listings; compare case-insensitively.
    return model.lower() in {n.lower() for n in names}


def _pull(client: Client, model: str, log: Callable[[str], None]) -> None:
    last = None
    for ev in client.pull(model):
        if ev.get("error"):
            raise OllamaError("pull failed: %s" % ev["error"])
        if ev.get("status") != last:
            last = ev.get("status")
            log("    " + str(last))


def run_sweep(
    client: Client,
    store: Store,
    repo: str,
    quants: List[Quant],
    suite: Suite,
    *,
    sweep: str,
    device_id: str,
    repeats: int = 1,
    cold: bool = False,
    pull: bool = False,
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[bench.PromptResult], None]] = None,
) -> List[SweepOutcome]:
    """Bench every quant in order. Missing quants without `pull` stop the sweep before it starts;
    an Ollama error on one quant is recorded and the sweep carries on."""
    names = client.tags()
    missing = [q.label for q in quants if not _installed(names, model_name(repo, q))]
    if missing and not pull:
        raise SweepError(
            "not installed in Ollama: %s; pass --pull to download them (into Ollama's own store, ~/.ollama)"
            % ", ".join(missing)
        )
    outcomes: List[SweepOutcome] = []
    for q in quants:
        model = model_name(repo, q)
        log("[%s] %s" % (q.label, model))
        try:
            if q.label in missing:
                log("  pulling into Ollama's store (~/.ollama) ...")
                _pull(client, model, log)
            run = bench.run(
                client, model, suite, device_id=device_id, repeats=repeats, cold=cold, hf_repo=repo, progress=progress
            )
        except OllamaError as e:
            log("  failed: %s" % e)
            outcomes.append(SweepOutcome(q, None, str(e)))
            continue
        run.quant = q.label
        rid = store.add(run, sweep=sweep)
        log("  run %d: score %.2f, %.1f tok/s" % (rid, run.score, run.tok_s_median))
        outcomes.append(SweepOutcome(q, rid, None))
    return outcomes
