"""Render shortlists and leaderboards as terminal tables, Markdown and HTML."""

from __future__ import annotations

import html
from typing import List, Optional, Sequence

from .devices import GIB, Device
from .jobs import SearchPlan
from .rank import Candidate, _params

CSS = (
    "body{font:14px/1.45 system-ui,sans-serif;margin:2rem;max-width:1100px;color:#1d1d1f}"
    "table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #ddd;padding:.35rem .5rem;"
    "text-align:left;vertical-align:top}th{background:#f4f4f6}td.n{text-align:right;font-variant-numeric:tabular-nums}"
    "ul{margin:.2rem 0;padding-left:1.1rem}code{font-size:12px}.note{color:#6e6e73}"
)


def _num(v, fmt="%.1f") -> str:
    return "-" if v is None else fmt % v


def _row_values(c: Candidate) -> List[str]:
    f = c.fit.file
    return [
        c.info.repo_id,
        f.quant or f.fmt,
        _params(c.info.params),
        "%.1f GB" % (c.fit.est_bytes / GIB),
        c.info.license or "?",
        "%.1f" % c.score,
        ("%d tok/s" % round(c.measured["tok_s"] or 0)) if c.measured else "",
    ]


SHORTLIST_HEAD = ["#", "repo", "file", "params", "est RAM", "licence", "score", "measured"]


def _text_table(head: Sequence[str], rows: List[List[str]]) -> str:
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)] if rows else [len(h) for h in head]
    line = lambda r: "  ".join(str(x).ljust(w) for x, w in zip(r, widths)).rstrip()  # noqa: E731
    return "\n".join([line(head), line(["-" * w for w in widths])] + [line(r) for r in rows])


def shortlist_table(cands: List[Candidate]) -> str:
    return _text_table(SHORTLIST_HEAD, [[str(i)] + _row_values(c) for i, c in enumerate(cands, 1)])


def _plan_line(plan: SearchPlan) -> str:
    s = "Searched %s" % ", ".join(plan.pipeline_tags)
    if plan.search_terms:
        s += " for %s" % ", ".join(plan.search_terms)
    s += " (plan: %s)" % plan.source
    return s


def _all_notes(plan: SearchPlan, notes: Optional[List[str]]) -> List[str]:
    return [n for n in [plan.note] + list(notes or []) if n]


def shortlist_markdown(
    cands: List[Candidate], device: Device, plan: SearchPlan, task: str = "", notes: Optional[List[str]] = None
) -> str:
    out = ["# Model Scout: %s" % device.name, ""]
    if task:
        out += ["Job: %s" % task, ""]
    out += [_plan_line(plan) + ".", ""]
    for n in _all_notes(plan, notes):
        out += ["> %s" % n, ""]
    out += ["| " + " | ".join(SHORTLIST_HEAD) + " |", "|" + "---|" * len(SHORTLIST_HEAD)]
    for i, c in enumerate(cands, 1):
        out.append("| %d | %s |" % (i, " | ".join(v.replace("|", "/") for v in _row_values(c))))
    out.append("")
    for i, c in enumerate(cands, 1):
        out.append("## %d. %s" % (i, c.info.repo_id))
        if c.summary:
            out += ["", c.summary]
        out.append("")
        out += ["- %s" % r for r in c.reasons]
        if c.ollama_ref:
            out.append("- bench it: `bin/bench run --model %s --suite suites/smoke.json --pull`" % c.ollama_ref)
        out.append("")
    return "\n".join(out)


def _page(title: str, body: str) -> str:
    return (
        '<!doctype html><html><head><meta charset="utf-8"><title>%s</title><style>%s</style></head>'
        "<body>%s</body></html>\n" % (html.escape(title), CSS, body)
    )


def shortlist_html(
    cands: List[Candidate], device: Device, plan: SearchPlan, task: str = "", notes: Optional[List[str]] = None
) -> str:
    e = html.escape
    parts = ["<h1>Model Scout: %s</h1>" % e(device.name)]
    if task:
        parts.append("<p>Job: %s</p>" % e(task))
    parts.append("<p>%s.</p>" % e(_plan_line(plan)))
    for n in _all_notes(plan, notes):
        parts.append('<p class="note">%s</p>' % e(n))
    parts.append("<table><tr>%s<th>why</th></tr>" % "".join("<th>%s</th>" % e(h) for h in SHORTLIST_HEAD))
    for i, c in enumerate(cands, 1):
        vals = [str(i)] + _row_values(c)
        why = "".join("<li>%s</li>" % e(r) for r in c.reasons)
        if c.summary:
            why = "<p>%s</p>" % e(c.summary) + "<ul>%s</ul>" % why
        else:
            why = "<ul>%s</ul>" % why
        if c.ollama_ref:
            why += "<code>%s</code>" % e(c.ollama_ref)
        parts.append("<tr>%s<td>%s</td></tr>" % ("".join("<td>%s</td>" % e(v) for v in vals), why))
    parts.append("</table>")
    return _page("Model Scout: %s" % device.name, "".join(parts))


LB_HEAD = ["model", "device", "suite", "score", "tok/s", "TTFT ms", "peak RAM MB", "runs"]


def _lb_values(r: dict) -> List[str]:
    return [
        r["model"],
        r["device"],
        r.get("suite_label") or r["suite"],
        _num(r["score"], "%.2f"),
        _num(r["tok_s"]),
        _num(r["ttft_ms"], "%.0f"),
        _num(r["peak_ram_mb"], "%.0f"),
        str(r["runs"]),
    ]


def leaderboard_table(rows: List[dict]) -> str:
    return _text_table(LB_HEAD, [_lb_values(r) for r in rows])


def leaderboard_markdown(rows: List[dict], title: Optional[str] = None) -> str:
    out = ["# %s" % (title or "Edge Bench leaderboard"), ""]
    out += ["| " + " | ".join(LB_HEAD) + " |", "|" + "---|" * len(LB_HEAD)]
    out += ["| " + " | ".join(v.replace("|", "/") for v in _lb_values(r)) + " |" for r in rows]
    return "\n".join(out) + "\n"


def leaderboard_html(rows: List[dict], title: Optional[str] = None) -> str:
    e = html.escape
    t = title or "Edge Bench leaderboard"
    body = "<h1>%s</h1><table><tr>%s</tr>" % (e(t), "".join("<th>%s</th>" % e(h) for h in LB_HEAD))
    for r in rows:
        vals = _lb_values(r)
        body += "<tr>%s</tr>" % "".join(
            '<td class="n">%s</td>' % e(v) if i >= 3 else "<td>%s</td>" % e(v) for i, v in enumerate(vals)
        )
    return _page(t, body + "</table>")
