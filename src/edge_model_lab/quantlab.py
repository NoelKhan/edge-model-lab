"""Quantisation Lab: bench one model at several quantisations and compare quality with memory."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional

from . import bench
from .report import CSS
from .leaderboard import Store
from .ollama import Client, OllamaError
from .suites import Suite

# bartowski names every file by its quant (incl. f16); Qwen's own repo calls F16 "fp16", which Ollama won't pull.
DEFAULT_REPO = "bartowski/Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_QUANTS = "F16,Q8_0,Q5_K_M,Q4_K_M,Q3_K_M"
THRESHOLD_PTS = 5.0
GB = 1_000_000_000


class SweepError(Exception):
    pass


@dataclass(frozen=True)
class Quant:
    label: str  # what the report shows, e.g. F16
    tag: str  # the Ollama tag in hf.co/<repo>:<tag>, e.g. Q4_K_M


@dataclass
class SweepOutcome:
    quant: Quant
    run_id: Optional[int]
    error: Optional[str]


def parse_quants(spec: str) -> List[Quant]:
    """`F16=f16,Q8_0` -> [Quant("F16", "f16"), Quant("Q8_0", "Q8_0")]."""
    out: List[Quant] = []
    for item in (spec or "").split(","):
        label, _, tag = (x.strip() for x in item.partition("="))
        if not label or ("=" in item and not tag):
            raise ValueError("bad quant %r in %r (use LABEL or LABEL=TAG, comma separated)" % (item.strip(), spec))
        if label.lower() in [q.label.lower() for q in out]:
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


def _size_on_disk(client: Client, model: str) -> Optional[int]:
    try:
        return next(
            (int(m.get("size") or 0) or None for m in client.models() if m["name"].lower() == model.lower()), None
        )
    except OllamaError:
        return None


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
        run.size_bytes = _size_on_disk(client, model)
        rid = store.add(run, sweep=sweep)
        log("  run %d: score %.2f, %.1f tok/s" % (rid, run.score, run.tok_s_median))
        outcomes.append(SweepOutcome(q, rid, None))
    return outcomes


# ---- report -------------------------------------------------------------------------------------


@dataclass
class QuantRow:
    label: str
    model: Optional[str] = None
    size_bytes: Optional[int] = None
    saved_pct: Optional[float] = None
    peak_ram_mb: Optional[float] = None
    score: Optional[float] = None
    lost_pts: Optional[float] = None
    tok_s: Optional[float] = None
    ttft_ms: Optional[float] = None
    newly_failing: List[str] = field(default_factory=list)
    error: Optional[str] = None
    is_baseline: bool = False


def _prompt_scores(run: dict) -> Dict[str, float]:
    acc: Dict[str, List[float]] = {}
    for r in run.get("results") or []:
        acc.setdefault(r["prompt_id"], []).append(r["score"] or 0.0)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def _ordered(rows: List[QuantRow], order: Optional[List[str]]) -> List[QuantRow]:
    if not order:
        return rows
    rank = {label: i for i, label in enumerate(order)}
    return sorted(rows, key=lambda r: rank.get(r.label, len(rank)))


def _compare(row: QuantRow, run: dict, base: QuantRow, base_run: dict) -> None:
    if row.size_bytes and base.size_bytes:
        row.saved_pct = round(100.0 * (1 - row.size_bytes / base.size_bytes), 1)
    row.lost_pts = round(100.0 * (base.score - row.score), 1)
    mine, theirs = _prompt_scores(run), _prompt_scores(base_run)
    row.newly_failing = sorted(p for p, s in mine.items() if p in theirs and s < theirs[p])


def build_rows(
    runs: List[dict],
    sizes: Dict[str, int],
    baseline: Optional[str] = None,
    failed: Optional[Dict[str, str]] = None,
    order: Optional[List[str]] = None,
) -> List[QuantRow]:
    """One row per quant. `runs` come from Store.sweep_runs; `sizes` map Ollama model name to bytes;
    `failed` maps quant label to the error of a quant that has no run."""
    size_of = {k.lower(): v for k, v in sizes.items()}
    rows, by_label = [], {}
    for run in runs:
        row = QuantRow(
            label=run["quant"] or run["model"],
            model=run["model"],
            size_bytes=run.get("size_bytes") or size_of.get(run["model"].lower()),
            peak_ram_mb=run["peak_ram_mb"],
            score=run["score"],
            tok_s=run["tok_s_median"],
            ttft_ms=run["ttft_ms_median"],
        )
        rows.append(row)
        by_label[row.label] = (row, run)
    rows += [QuantRow(label=k, error=v) for k, v in (failed or {}).items() if k not in by_label]
    rows = _ordered(rows, order)
    base_label = baseline or (rows[0].label if rows else None)
    if base_label in by_label:
        base, base_run = by_label[base_label]
        base.is_baseline = True
        for row, run in by_label.values():
            _compare(row, run, base, base_run)
    return rows


def _baseline(rows: List[QuantRow]) -> Optional[QuantRow]:
    return next((r for r in rows if r.is_baseline), None)


def verdict(rows: List[QuantRow]) -> str:
    base = _baseline(rows)
    if base is None:
        return "No baseline run, so no verdict."
    sized = [r for r in rows if r.saved_pct is not None and not r.is_baseline]
    if not sized:
        return "No size data for %s and the other quants, so no verdict (sizes come from Ollama)." % base.label
    ok = [r for r in sized if r.lost_pts <= THRESHOLD_PTS]
    best = min(ok, key=lambda r: r.size_bytes) if ok else None
    if best is None or best.saved_pct <= 0:
        return "Nothing smaller stays within %g points of %s: only %s keeps its quality." % (
            THRESHOLD_PTS,
            base.label,
            base.label,
        )
    return "%s is the smallest quant within %g points of %s: %.0f%% less memory, %.1f points lost." % (
        best.label,
        THRESHOLD_PTS,
        base.label,
        best.saved_pct,
        best.lost_pts,
    )


def _n(v, fmt="%.1f") -> str:
    return "-" if v is None else fmt % v


HEAD = ["quant", "size", "memory saved", "peak RAM", "score", "quality lost", "tok/s", "TTFT", "newly failing"]


def _values(r: QuantRow) -> List[str]:
    if r.error:
        return [r.label, "-", "-", "-", "-", "-", "-", "-", "failed: " + " ".join(r.error.split())]
    return [
        r.label,
        "-" if r.size_bytes is None else "%.1f GB" % (r.size_bytes / GB),
        _n(r.saved_pct, "%.0f%%"),
        _n(r.peak_ram_mb, "%.0f MiB"),
        _n(r.score, "%.2f"),
        _n(r.lost_pts, "%.1f pts"),
        _n(r.tok_s),
        _n(r.ttft_ms, "%.0f ms"),
        ", ".join(r.newly_failing),
    ]


def _bars(rows: List[QuantRow], width: int = 30) -> List[str]:
    biggest = max([r.size_bytes for r in rows if r.size_bytes] or [1])
    out = []
    for r in rows:
        if r.error or r.score is None:
            out.append("%-8s (failed)" % r.label)
            continue
        mem = "█" * max(1, round(width * (r.size_bytes or 0) / biggest)) if r.size_bytes else ""
        qual = "█" * round(width * r.score)
        out.append(
            "%-8s memory  %-*s %s" % (r.label, width, mem, "-" if not r.size_bytes else "%.1f GB" % (r.size_bytes / GB))
        )
        out.append("%-8s quality %-*s %.2f" % ("", width, qual, r.score))
    return out


def _intro(rows: List[QuantRow], meta: dict) -> str:
    base = _baseline(rows)
    return "Suite `%s` on `%s`, sweep `%s`. Compared with %s; quality lost is in score points (0-100)." % (
        meta.get("suite"),
        meta.get("device"),
        meta.get("sweep"),
        base.label if base else "no baseline",
    )


def sweep_markdown(rows: List[QuantRow], meta: dict) -> str:
    out = ["# Quantisation Lab: %s" % meta.get("repo"), "", _intro(rows, meta), "", "**%s**" % verdict(rows), ""]
    out += ["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    out += ["| " + " | ".join(v.replace("|", "/") for v in _values(r)) + " |" for r in rows]
    out += ["", "## Quality vs memory", "", "```"] + _bars(rows) + ["```", ""]
    return "\n".join(out)


def _svg(rows: List[QuantRow]) -> str:
    w, h, m = 640, 360, 50
    pts = [r for r in rows if r.saved_pct is not None and r.score is not None]
    lo = min([0.0] + [r.saved_pct for r in pts])  # a quant bigger than the baseline saves a negative amount
    x = lambda v: m + (w - 2 * m) * (min(v, 100.0) - lo) / (100.0 - lo)  # noqa: E731
    y = lambda v: h - m - (h - 2 * m) * v  # noqa: E731
    e = html.escape
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" role="img">' % (w, h)]
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#888"/>' % (m, h - m, w - m, h - m))
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#888"/>' % (m, m, m, h - m))
    for t in ([round(lo)] if lo < 0 else []) + [0, 25, 50, 75, 100]:
        parts.append('<text x="%.0f" y="%d" font-size="11" text-anchor="middle">%d%%</text>' % (x(t), h - m + 16, t))
    for t in (0, 0.5, 1):
        parts.append('<text x="%d" y="%.0f" font-size="11" text-anchor="end">%.1f</text>' % (m - 6, y(t) + 4, t))
    parts.append(
        '<text x="%d" y="%d" font-size="12" text-anchor="middle">memory saved vs baseline</text>' % (w / 2, h - 8)
    )
    parts.append(
        '<text x="14" y="%d" font-size="12" transform="rotate(-90 14 %d)" text-anchor="middle">score</text>'
        % (h / 2, h / 2)
    )
    if len(pts) > 1:
        line = " ".join("%.1f,%.1f" % (x(r.saved_pct), y(r.score)) for r in pts)
        parts.append('<polyline points="%s" fill="none" stroke="#0a84ff" stroke-width="2"/>' % line)
    for r in pts:
        cx, cy = x(r.saved_pct), y(r.score)
        parts.append(
            '<circle cx="%.1f" cy="%.1f" r="5" fill="#0a84ff"><title>%s: %.2f</title></circle>'
            % (cx, cy, e(r.label), r.score)
        )
        parts.append('<text x="%.1f" y="%.1f" font-size="12">%s</text>' % (cx + 7, cy - 7, e(r.label)))
    return "".join(parts) + "</svg>"


def sweep_html(rows: List[QuantRow], meta: dict) -> str:
    e = html.escape
    title = "Quantisation Lab: %s" % meta.get("repo")
    body = "<h1>%s</h1><p>%s</p><p><strong>%s</strong></p>" % (
        e(title),
        e(_intro(rows, meta)).replace("`", ""),
        e(verdict(rows)),
    )
    body += "<h2>Quality vs memory</h2>" + _svg(rows)
    body += "<h2>Per quant</h2><table><tr>%s</tr>" % "".join("<th>%s</th>" % e(h) for h in HEAD)
    for r in rows:
        body += "<tr>%s</tr>" % "".join(
            '<td class="n">%s</td>' % e(v) if 0 < i < 8 else "<td>%s</td>" % e(v) for i, v in enumerate(_values(r))
        )
    return (
        '<!doctype html><html><head><meta charset="utf-8"><title>%s</title><style>%s</style></head>'
        "<body>%s</table></body></html>\n" % (e(title), CSS, body)
    )
