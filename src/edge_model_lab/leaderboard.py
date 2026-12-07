"""Local leaderboard of bench runs (SQLite in the data dir)."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional

from .bench import RunResult
from .paths import data_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL, device TEXT NOT NULL, backend TEXT NOT NULL, model TEXT NOT NULL,
  hf_repo TEXT, quant TEXT, suite TEXT NOT NULL, suite_hash TEXT NOT NULL, prompts INTEGER NOT NULL,
  tok_s_median REAL, ttft_ms_median REAL, peak_ram_mb REAL, score REAL, ollama_version TEXT
);
CREATE TABLE IF NOT EXISTS results (
  run_id INTEGER NOT NULL REFERENCES runs(id), prompt_id TEXT NOT NULL, ttft_ms REAL, tok_s REAL,
  eval_count INTEGER, score REAL, failed TEXT, response TEXT
);
"""


class Store:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else data_dir() / "leaderboard.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)
            have = [r[1] for r in c.execute("PRAGMA table_info(runs)")]
            for col, kind in (("sweep", "TEXT"), ("size_bytes", "INTEGER")):
                if col not in have:
                    c.execute("ALTER TABLE runs ADD COLUMN %s %s" % (col, kind))  # nosec B608 - fixed names

    @contextmanager
    def _conn(self):
        """Commit on success, roll back on error, and always close."""
        c = sqlite3.connect(str(self.path))
        c.row_factory = sqlite3.Row
        try:
            with c:
                yield c
        finally:
            c.close()

    def add(self, run: RunResult, backend: str = "ollama", sweep: Optional[str] = None) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO runs (ts, device, backend, model, hf_repo, quant, suite, suite_hash, prompts,"
                " tok_s_median, ttft_ms_median, peak_ram_mb, score, ollama_version, sweep,"
                " size_bytes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run.started_at,
                    run.device,
                    backend,
                    run.model,
                    run.hf_repo,
                    run.quant,
                    run.suite,
                    run.suite_hash,
                    len(run.results),
                    run.tok_s_median,
                    run.ttft_ms_median,
                    run.peak_ram_mb,
                    run.score,
                    run.ollama_version,
                    sweep,
                    run.size_bytes,
                ),
            )
            rid = cur.lastrowid
            c.executemany(
                "INSERT INTO results VALUES (?,?,?,?,?,?,?,?)",
                [
                    (rid, r.prompt_id, r.ttft_ms, r.tok_s, r.eval_count, r.score, ",".join(r.failed), r.response)
                    for r in run.results
                ],
            )
        return rid

    def results(self, run_id: int) -> List[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM results WHERE run_id=?", (run_id,))]

    def sweep_runs(self, sweep: str) -> List[dict]:
        """Runs of one sweep in the order they ran, each with its per-prompt `results`."""
        with self._conn() as c:
            runs = [dict(r) for r in c.execute("SELECT * FROM runs WHERE sweep=? ORDER BY id", (sweep,))]
            for r in runs:
                r["results"] = [dict(x) for x in c.execute("SELECT * FROM results WHERE run_id=?", (r["id"],))]
        return runs

    def sweeps(self) -> List[str]:
        with self._conn() as c:
            q = "SELECT sweep FROM runs WHERE sweep IS NOT NULL GROUP BY sweep ORDER BY MIN(id)"
            return [r[0] for r in c.execute(q)]

    def best(self, device: Optional[str] = None, suite: Optional[str] = None) -> List[dict]:
        """Best run per (model, device, suite version): highest score, then tok/s. Sorted best first.
        suite_label is the suite name, plus a short hash when that suite has been edited between runs."""
        q, args = "SELECT * FROM runs WHERE 1=1", []
        if device:
            q += " AND device=?"
            args.append(device)
        if suite:
            q += " AND suite=?"
            args.append(suite)
        groups: dict = {}
        with self._conn() as c:
            for r in c.execute(q, args):
                key = (r["model"], r["device"], r["suite"], r["suite_hash"])
                g = groups.setdefault(key, {"best": None, "runs": 0})
                g["runs"] += 1
                if g["best"] is None or (r["score"], r["tok_s_median"] or 0) > (
                    g["best"]["score"],
                    g["best"]["tok_s_median"] or 0,
                ):
                    g["best"] = r
        versions: dict = {}
        for _, _, suite, h in groups:
            versions.setdefault(suite, set()).add(h)
        rows = []
        for g in groups.values():
            b = g["best"]
            rows.append(
                {
                    "model": b["model"],
                    "hf_repo": b["hf_repo"],
                    "quant": b["quant"],
                    "device": b["device"],
                    "suite": b["suite"],
                    "suite_hash": b["suite_hash"],
                    "suite_label": (
                        b["suite"] if len(versions[b["suite"]]) == 1 else "%s@%s" % (b["suite"], b["suite_hash"][:6])
                    ),
                    "tok_s": b["tok_s_median"],
                    "ttft_ms": b["ttft_ms_median"],
                    "peak_ram_mb": b["peak_ram_mb"],
                    "score": b["score"],
                    "runs": g["runs"],
                    "ts": b["ts"],
                }
            )
        rows.sort(key=lambda r: (r["score"] or 0, r["tok_s"] or 0), reverse=True)
        return rows

    def measured_for(self, device: str, repo_or_model: str) -> Optional[dict]:
        rows = [r for r in self.best(device=device) if repo_or_model in (r["hf_repo"], r["model"])]
        return rows[0] if rows else None
