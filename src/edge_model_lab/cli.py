"""Command line: `scout` (find models) and `bench` (measure them)."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from . import devices, fit, jobs, quantlab, rank, report
from . import bench as bench_mod
from . import suites as suites_mod
from .devices import GIB
from .hub import Hub, HubError
from .leaderboard import Store
from .ollama import DEFAULT_URL, Client, OllamaError
from .paths import data_dir

MAX_TAGS, MAX_CANDIDATES = 3, 30


class CliError(Exception):
    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="edge-model-lab")
    p.add_argument("--debug", action="store_true", help="show tracebacks")
    p.add_argument("--ollama-url", default=DEFAULT_URL)
    top = p.add_subparsers(dest="tool", required=True)

    scout = top.add_parser("scout", help="find models that fit a device").add_subparsers(dest="cmd", required=True)
    f = scout.add_parser("find", help="ranked shortlist for a device and a job")
    f.add_argument("--device", required=True)
    f.add_argument("--task", required=True, help='what the model should do, e.g. "summarise call sheets"')
    f.add_argument("--top", type=int, default=10)
    f.add_argument("--license", action="append", help="allowed licence (repeatable); default: permissive list")
    f.add_argument("--any-license", action="store_true")
    f.add_argument("--allow-gated", action="store_true")
    f.add_argument("--no-llm", action="store_true", help="don't ask the local model to plan or summarise")
    f.add_argument("--llm-model", default="mistral:7b-instruct")
    f.add_argument("--refresh", action="store_true", help="ignore the 24 h Hub cache")
    f.add_argument("--show-rejected", action="store_true")
    f.add_argument("--json", action="store_true")
    f.add_argument("--report", choices=["md", "html"])
    scout.add_parser("devices", help="list device profiles")

    b = top.add_parser("bench", help="measure models in Ollama").add_subparsers(dest="cmd", required=True)
    r = b.add_parser("run", help="run a prompt suite against a model")
    r.add_argument("--model", required=True, help="Ollama model name, or hf.co/<repo>:<quant>")
    r.add_argument("--suite", required=True, help="path to a suite JSON file")
    r.add_argument("--device", default="mac-m4-24gb")
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--cold", action="store_true", help="skip the warm-up generate")
    r.add_argument("--pull", action="store_true", help="download the model into Ollama's store if missing")
    r.add_argument("--hf-repo", help="HF repo this model came from (links it to Scout results)")
    sw = b.add_parser("sweep", help="bench one model at several quantisations and chart quality vs memory")
    sw.add_argument("--repo", default=quantlab.DEFAULT_REPO, help="HF GGUF repo (default %(default)s)")
    sw.add_argument("--suite", required=True, help="path to a suite JSON file")
    sw.add_argument("--quants", default=quantlab.DEFAULT_QUANTS, help="LABEL[=TAG],... (default %(default)s)")
    sw.add_argument("--baseline", help="quant label to compare with (default: the first)")
    sw.add_argument("--device", default="mac-m4-24gb")
    sw.add_argument("--repeats", type=int, default=1)
    sw.add_argument("--cold", action="store_true", help="skip the warm-up generate")
    sw.add_argument("--pull", action="store_true", help="download missing quants into Ollama's store (~/.ollama)")
    sw.add_argument("--report", choices=["md", "html"], default="md")
    sr = b.add_parser("sweep-report", help="rebuild a sweep's report from the leaderboard")
    sr.add_argument("--sweep", help="sweep id (printed by `bench sweep`); omit to list sweeps")
    sr.add_argument("--baseline", help="quant label to compare with (default: the first)")
    sr.add_argument("--report", choices=["md", "html"], default="md")
    lb = b.add_parser("leaderboard", help="best run per model, device and suite")
    lb.add_argument("--device")
    lb.add_argument("--suite")
    lb.add_argument("--format", choices=["table", "md", "html"], default="table")
    return p


def _write_report(name: str, text: str) -> Path:
    folder = data_dir() / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("%s-%s" % (datetime.now().strftime("%Y%m%d-%H%M%S"), name))
    path.write_text(text)
    return path


def _search_tags(plan: jobs.SearchPlan, device: devices.Device) -> List[str]:
    tags = [t for t in plan.pipeline_tags if device.allowed_tags is None or t in device.allowed_tags][:MAX_TAGS]
    if not tags:
        raise CliError(
            "%s can't run %s models (it runs: %s)"
            % (device.id, ", ".join(plan.pipeline_tags), ", ".join(device.allowed_tags or ()))
        )
    return tags


def _search_ids(hub: Hub, plan: jobs.SearchPlan, device: devices.Device):
    """Repo ids (most downloaded first) and an optional note about failed searches."""
    terms = list(plan.search_terms[:2]) + [None]
    queries = [(t, f, q) for t in _search_tags(plan, device) for f in device.formats for q in terms]
    found: dict = {}
    errors = []
    for tag, fmt, term in queries:
        try:
            for m in hub.search(tag, fmt, term):
                found.setdefault(m["id"], m.get("downloads") or 0)
        except HubError as e:
            errors.append(e)
    if errors and not found:
        raise CliError(str(errors[0]), 2)
    note = "%d of %d Hub searches failed; results may be incomplete" % (len(errors), len(queries)) if errors else None
    return sorted(found, key=lambda i: found[i], reverse=True)[:MAX_CANDIDATES], note


def _search(hub: Hub, plan: jobs.SearchPlan, device: devices.Device):
    ids, note = _search_ids(hub, plan, device)
    infos, failed = [], []
    for rid in ids:
        try:
            infos.append(hub.detail(rid))
        except HubError as e:
            failed.append((rid, "details unavailable: %s" % e))
    if ids and not infos:
        raise CliError(failed[0][1], 2)
    return infos, failed, note


def _summarise(client: Client, model: str, cands: List[rank.Candidate], task: str) -> None:
    """One plain-English sentence per top candidate. Facts come from the reasons only."""
    for c in cands[:5]:
        prompt = (
            "In one sentence (max 30 words), tell someone choosing a model for '%s' why %s is a good pick. "
            "Use only these facts: %s" % (task, c.info.repo_id, "; ".join(c.reasons))
        )
        try:
            text = client.generate(model, prompt, options={"temperature": 0, "seed": 42}, timeout=30)["response"]
        except (OllamaError, KeyError, TypeError):
            return
        c.summary = " ".join(text.strip().split())[:300] or None


def _cand_json(c: rank.Candidate) -> dict:
    f = c.fit.file
    return {
        "repo": c.info.repo_id,
        "file": f.name,
        "format": f.fmt,
        "quant": f.quant,
        "params": c.info.params,
        "est_ram_gb": round(c.fit.est_bytes / GIB, 2),
        "license": c.info.license,
        "downloads": c.info.downloads,
        "score": c.score,
        "reasons": c.reasons,
        "summary": c.summary,
        "measured": c.measured,
        "ollama": c.ollama_ref,
    }


def _no_fit_message(device, rejected, show) -> str:
    msg = "no model fits %s for that job" % device.id
    if rejected:
        msg += " (%d rejected; --show-rejected for why)" % len(rejected)
    if show:
        msg += "\n" + "\n".join("  %s: %s" % r for r in rejected)
    return msg


def _licenses(a):
    if a.any_license:
        return None
    return set(x.lower() for x in a.license) if a.license else rank.DEFAULT_LICENSES


def _scout_find(a, hub: Optional[Hub], client: Client, store: Store) -> int:
    try:
        device = devices.get(a.device)
    except devices.UnknownDevice as e:
        raise CliError(e.args[0])
    plan = jobs.plan(a.task, client, llm_model=a.llm_model, use_llm=not a.no_llm)
    hub = hub or Hub(refresh=a.refresh)
    infos, failed, search_note = _search(hub, plan, device)
    kept, rejected = rank.rank(
        infos,
        plan,
        device,
        measured_lookup=lambda repo: store.measured_for(device.id, repo),
        licenses=_licenses(a),
        allow_gated=a.allow_gated,
    )
    rejected += failed
    kept = kept[: max(1, a.top)]
    if not kept:
        raise CliError(_no_fit_message(device, rejected, a.show_rejected))
    if not a.no_llm and plan.source.endswith("llm"):
        _summarise(client, a.llm_model, kept, a.task)
    notes = [n for n in (plan.note, hub.stale_note, search_note) if n]
    if a.json:
        for n in notes:
            print("note: %s" % n, file=sys.stderr)
        print(json.dumps([_cand_json(c) for c in kept], indent=2))
        return 0
    for n in notes:
        print("note: %s" % n)
    _print_shortlist(kept, rejected if a.show_rejected else [], device, plan)
    if a.report:
        render = report.shortlist_markdown if a.report == "md" else report.shortlist_html
        path = _write_report(
            "scout-%s.%s" % (device.id, a.report),
            render(kept, device, plan, a.task, notes=[n for n in notes if n != plan.note]),
        )
        print("\nreport: %s" % path)
    return 0


def _print_shortlist(kept, rejected, device, plan) -> None:
    print("%s - %s\n" % (device.name, report._plan_line(plan)))
    print(report.shortlist_table(kept))
    for i, c in enumerate(kept[:3], 1):
        print("\n%d. %s" % (i, c.info.repo_id))
        if c.summary:
            print("   " + c.summary)
        for r in c.reasons:
            print("   - " + r)
        if c.ollama_ref:
            print("   - bench: bin/bench run --model %s --suite suites/smoke.json --pull" % c.ollama_ref)
    if rejected:
        print("\nrejected:")
        for rid, why in rejected:
            print("  %s: %s" % (rid, why))


def _installed(client: Client, model: str) -> bool:
    names = client.tags()
    return model in names or (":" not in model and model + ":latest" in names)


def _bench_run(a, client: Client, store: Store) -> int:
    try:
        suite = suites_mod.load(a.suite)
    except suites_mod.SuiteError as e:
        raise CliError("bad suite: %s" % e)
    if not client.available():
        raise CliError("Ollama isn't answering at %s; start it with `ollama serve`" % client.base_url, 3)
    try:
        if not _installed(client, a.model):
            if not a.pull:
                raise CliError(
                    "%s is not installed in Ollama; pass --pull to download it (into Ollama's own store, ~/.ollama)"
                    % a.model
                )
            print("pulling %s into Ollama's store (~/.ollama) ..." % a.model)
            last = None
            for ev in client.pull(a.model):
                if ev.get("error"):
                    raise CliError("pull failed: %s" % ev["error"])
                if ev.get("status") != last:
                    last = ev.get("status")
                    print("  " + str(last))
        print("benching %s on suite %s (%d prompts x %d)" % (a.model, suite.name, len(suite.prompts), a.repeats))

        def progress(r):
            print(
                "  %-16s %6.1f tok/s  ttft %s  score %.2f%s"
                % (
                    r.prompt_id,
                    r.tok_s,
                    "-" if r.ttft_ms is None else "%.0f ms" % r.ttft_ms,
                    r.score,
                    ("  failed: " + ", ".join(r.failed)) if r.failed else "",
                )
            )

        res = bench_mod.run(
            client,
            a.model,
            suite,
            device_id=a.device,
            repeats=a.repeats,
            cold=a.cold,
            hf_repo=a.hf_repo,
            progress=progress,
        )
    except OllamaError as e:
        raise CliError(str(e), 3)
    rid = store.add(res)
    print(
        "run %d: %.1f tok/s median, TTFT %s, peak RAM %s, score %.2f"
        % (
            rid,
            res.tok_s_median,
            "-" if res.ttft_ms_median is None else "%.0f ms" % res.ttft_ms_median,
            "-" if res.peak_ram_mb is None else "%.0f MB" % res.peak_ram_mb,
            res.score,
        )
    )
    return 0


def _sizes(client: Client) -> dict:
    try:
        return {m["name"]: int(m.get("size") or 0) for m in client.models()}
    except OllamaError:
        return {}


def _sweep_report(rows, meta: dict, fmt: str) -> Path:
    text = quantlab.sweep_html(rows, meta) if fmt == "html" else quantlab.sweep_markdown(rows, meta)
    return _write_report("sweep-%s.%s" % (meta["sweep"], fmt), text)


def _sweep_setup(a):
    try:
        quants = quantlab.parse_quants(a.quants)
        suite = suites_mod.load(a.suite)
    except ValueError as e:  # SuiteError is a ValueError
        raise CliError(str(e))
    if a.baseline and a.baseline not in [q.label for q in quants]:
        raise CliError("baseline %s is not one of the quants (%s)" % (a.baseline, ", ".join(q.label for q in quants)))
    return quants, suite


def _bench_sweep(a, client: Client, store: Store) -> int:
    quants, suite = _sweep_setup(a)
    if not client.available():
        raise CliError("Ollama isn't answering at %s; start it with `ollama serve`" % client.base_url, 3)
    sweep = quantlab.sweep_id(a.repo, datetime.utcnow())
    print("sweep %s: %s, %d quants, suite %s" % (sweep, a.repo, len(quants), suite.name))
    try:
        outcomes = quantlab.run_sweep(
            client,
            store,
            a.repo,
            quants,
            suite,
            sweep=sweep,
            device_id=a.device,
            repeats=a.repeats,
            cold=a.cold,
            pull=a.pull,
        )
    except quantlab.SweepError as e:
        raise CliError(str(e))
    failed = {o.quant.label: o.error for o in outcomes if o.error}
    rows = quantlab.build_rows(
        store.sweep_runs(sweep), _sizes(client), a.baseline, failed=failed, order=[q.label for q in quants]
    )
    meta = {"repo": a.repo, "suite": suite.name, "device": a.device, "sweep": sweep}
    print(quantlab.verdict(rows))
    print("rebuild later with: bin/bench sweep-report --sweep %s" % sweep)
    print("report: %s" % _sweep_report(rows, meta, a.report))
    return 0 if len(failed) < len(outcomes) else 1


def _bench_sweep_report(a, client: Client, store: Store) -> int:
    if not a.sweep:
        ids = store.sweeps()
        print("\n".join(ids) if ids else "no sweeps yet; run: bin/bench sweep --suite suites/quant-quality.json --pull")
        return 0
    runs = store.sweep_runs(a.sweep)
    if not runs:
        raise CliError("no runs for sweep %s (list them with: bin/bench sweep-report)" % a.sweep)
    labels = [r["quant"] or r["model"] for r in runs]
    if a.baseline and a.baseline not in labels:
        raise CliError("baseline %s is not in sweep %s (%s)" % (a.baseline, a.sweep, ", ".join(labels)))
    rows = quantlab.build_rows(runs, _sizes(client), a.baseline)
    print("compared with %s" % (a.baseline or labels[0]))
    first = runs[0]
    meta = {"repo": first["hf_repo"], "suite": first["suite"], "device": first["device"], "sweep": a.sweep}
    print("report: %s" % _sweep_report(rows, meta, a.report))
    return 0


def _leaderboard(a, store: Store) -> int:
    rows = store.best(device=a.device, suite=a.suite)
    if not rows:
        print("no runs yet; try: bin/bench run --model <ollama model> --suite suites/smoke.json")
        return 0
    if a.format == "table":
        print(report.leaderboard_table(rows))
        return 0
    text = report.leaderboard_markdown(rows) if a.format == "md" else report.leaderboard_html(rows)
    print("report: %s" % _write_report("leaderboard.%s" % a.format, text))
    return 0


def main(
    argv: Optional[List[str]] = None,
    *,
    hub: Optional[Hub] = None,
    client: Optional[Client] = None,
    store: Optional[Store] = None,
) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    debug = "--debug" in argv
    a = _parser().parse_args([x for x in argv if x != "--debug"])
    a.debug = debug
    try:
        if a.tool == "scout" and a.cmd == "devices":
            for d in devices.load().values():
                size = fit.gb(d.budget_bytes) if d.budget_bytes >= GIB / 10 else "%d MB" % (d.budget_bytes // 2**20)
                print("%-14s %-30s %8s  %-18s %s" % (d.id, d.name, size, ",".join(d.formats), d.notes))
            return 0
        client = client or Client(a.ollama_url)
        store = store or Store()
        if a.tool == "scout":
            return _scout_find(a, hub, client, store)
        if a.cmd == "run":
            return _bench_run(a, client, store)
        if a.cmd == "sweep":
            return _bench_sweep(a, client, store)
        if a.cmd == "sweep-report":
            return _bench_sweep_report(a, client, store)
        return _leaderboard(a, store)
    except CliError as e:
        print("error: %s" % e, file=sys.stderr)
        return e.code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001 - last-resort message instead of a traceback
        if a.debug:
            raise
        print("error: %s (run with --debug for the traceback)" % e, file=sys.stderr)
        traceback.clear_frames(sys.exc_info()[2])
        return 1


def scout_main() -> int:
    return main(["scout"] + sys.argv[1:])


def bench_main() -> int:
    return main(["bench"] + sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
