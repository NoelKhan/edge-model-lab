import json

import pytest

from conftest import FakeHubTransport
from edge_model_lab import cli, hub, leaderboard, ollama
from edge_model_lab.bench import PromptResult, RunResult
from edge_model_lab.paths import PROJECT_ROOT
from fakes import FakeOllama

REPOS = [
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "bartowski/Llama-3.2-1B-Instruct-GGUF",
    "lmstudio-community/gemma-3-1b-it-GGUF",
    "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
]


class SearchAll(FakeHubTransport):
    """Every search returns the four fixture repos; details come from fixtures."""

    def __call__(self, url):
        if "/api/models?" in url:
            self.calls.append(url)
            return [{"id": r, "downloads": 1} for r in REPOS]
        return super().__call__(url)


def _hub(tmp_path, transport=None):
    return hub.Hub(transport=transport or SearchAll(), cache_dir=tmp_path / "cache")


def _down():
    return ollama.Client(transport=FakeOllama(down=True))


def _store(tmp_path):
    return leaderboard.Store(tmp_path / "lb.sqlite")


def test_scout_json_output(tmp_path, capsys):
    rc = cli.main(
        ["scout", "find", "--device", "pi5-8gb", "--task", "summarise call sheets", "--no-llm", "--json"],
        hub=_hub(tmp_path),
        client=_down(),
        store=_store(tmp_path),
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["repo"] for r in out][0] == "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
    first = out[0]
    assert first["quant"] == "Q4_K_M" and first["format"] == "gguf"
    assert first["ollama"] == "hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M"
    assert 0.9 < first["est_ram_gb"] < 1.1 and first["score"] > 0 and first["reasons"]


def test_scout_table_and_top(tmp_path, capsys):
    rc = cli.main(
        ["scout", "find", "--device", "pi5-8gb", "--task", "summarise", "--no-llm", "--top", "2"],
        hub=_hub(tmp_path),
        client=_down(),
        store=_store(tmp_path),
    )
    out = capsys.readouterr().out
    assert rc == 0 and "Qwen/Qwen2.5-0.5B-Instruct-GGUF" in out and "Mistral" not in out


def test_scout_report_md_written(tmp_path, capsys):
    rc = cli.main(
        ["scout", "find", "--device", "pi5-8gb", "--task", "summarise", "--no-llm", "--report", "md"],
        hub=_hub(tmp_path),
        client=_down(),
        store=_store(tmp_path),
    )
    path = capsys.readouterr().out.strip().splitlines()[-1].split("report: ")[-1]
    assert rc == 0 and path.endswith(".md")
    assert "# Model Scout" in open(path).read()


def test_scout_show_rejected(tmp_path, capsys):
    cli.main(
        ["scout", "find", "--device", "pi5-4gb", "--task", "summarise", "--no-llm", "--show-rejected"],
        hub=_hub(tmp_path),
        client=_down(),
        store=_store(tmp_path),
    )
    out = capsys.readouterr().out
    assert "TheBloke/Mistral-7B-Instruct-v0.2-GGUF" in out and "budget 2.5 GB" in out


def test_scout_unknown_device_exit1(tmp_path, capsys):
    rc = cli.main(["scout", "find", "--device", "toaster", "--task", "x"], hub=_hub(tmp_path), client=_down())
    assert rc == 1 and "unknown device" in capsys.readouterr().err


def test_scout_hub_down_exit2(tmp_path, capsys):
    def offline(url):
        raise hub.HubError("HF Hub unreachable: no route")

    rc = cli.main(
        ["scout", "find", "--device", "pi5-8gb", "--task", "summarise", "--no-llm"],
        hub=_hub(tmp_path, offline),
        client=_down(),
        store=_store(tmp_path),
    )
    assert rc == 2 and "unreachable" in capsys.readouterr().err


def test_scout_no_matches_exit1(tmp_path, capsys):
    rc = cli.main(
        ["scout", "find", "--device", "esp32-s3-8mb", "--task", "summarise", "--no-llm"],
        hub=_hub(tmp_path),
        client=_down(),
        store=_store(tmp_path),
    )
    assert rc == 1 and "esp32-s3-8mb" in capsys.readouterr().err


def test_scout_shows_measured(tmp_path, capsys):
    s = _store(tmp_path)
    res = [PromptResult("p", 90.0, 77.0, 10, "x", 1.0, [])]
    s.add(
        RunResult(
            "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M",
            "pi5-8gb",
            "smoke",
            "h",
            res,
            77.0,
            90.0,
            1200.0,
            1.0,
            "0.40.3",
            "bartowski/Llama-3.2-1B-Instruct-GGUF",
            "Q4_K_M",
            "2026-12-04T00:00:00Z",
        )
    )
    cli.main(
        ["scout", "find", "--device", "pi5-8gb", "--task", "summarise", "--no-llm", "--json"],
        hub=_hub(tmp_path),
        client=_down(),
        store=s,
    )
    out = json.loads(capsys.readouterr().out)
    llama = [r for r in out if r["repo"].startswith("bartowski")][0]
    assert llama["measured"]["tok_s"] == 77.0
    assert out[0]["repo"].startswith("bartowski")


def test_scout_devices_lists_profiles(capsys):
    assert cli.main(["scout", "devices"]) == 0
    assert "esp32-s3-8mb" in capsys.readouterr().out


def _ollama(installed=("mistral:7b-instruct",)):
    return ollama.Client(
        transport=FakeOllama(
            {
                ("GET", "/api/version"): {"version": "0.40.3"},
                ("GET", "/api/tags"): {"models": [{"name": n} for n in installed]},
                ("GET", "/api/ps"): {"models": [{"name": "mistral:7b-instruct", "size": 5 * 1024**3}]},
                ("POST", "/api/generate"): lambda b: (
                    [
                        {"response": 'Paris 42 {"name": "Sam", "age": 30}'},
                        {"done": True, "eval_count": 9, "eval_duration": 3e8},
                    ]
                    if b["stream"]
                    else {"response": "OK"}
                ),
            }
        )
    )


SMOKE = str(PROJECT_ROOT / "suites" / "smoke.json")


def test_bench_run_stores_row(tmp_path, capsys):
    s = _store(tmp_path)
    rc = cli.main(["bench", "run", "--model", "mistral:7b-instruct", "--suite", SMOKE], client=_ollama(), store=s)
    assert rc == 0
    row = s.best()[0]
    assert row["model"] == "mistral:7b-instruct" and row["tok_s"] == pytest.approx(30.0)
    assert row["peak_ram_mb"] == pytest.approx(5120.0)
    assert "tok/s" in capsys.readouterr().out


def test_bench_latest_tag_matches_bare_name(tmp_path):
    rc = cli.main(
        ["bench", "run", "--model", "mistral", "--suite", SMOKE],
        client=_ollama(("mistral:latest",)),
        store=_store(tmp_path),
    )
    assert rc == 0


def test_bench_model_missing_exit1_message(tmp_path, capsys):
    rc = cli.main(["bench", "run", "--model", "qwen:0.5b", "--suite", SMOKE], client=_ollama(), store=_store(tmp_path))
    err = capsys.readouterr().err
    assert rc == 1 and "not installed" in err and "--pull" in err


def test_bench_ollama_down_exit3(tmp_path, capsys):
    rc = cli.main(["bench", "run", "--model", "m", "--suite", SMOKE], client=_down(), store=_store(tmp_path))
    assert rc == 3 and "ollama serve" in capsys.readouterr().err


def test_bench_bad_suite_exit1(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    rc = cli.main(["bench", "run", "--model", "m", "--suite", str(bad)], client=_ollama(), store=_store(tmp_path))
    assert rc == 1 and "suite" in capsys.readouterr().err


def test_leaderboard_md(tmp_path, capsys):
    s = _store(tmp_path)
    cli.main(["bench", "run", "--model", "mistral:7b-instruct", "--suite", SMOKE], client=_ollama(), store=s)
    capsys.readouterr()
    assert cli.main(["bench", "leaderboard", "--format", "md"], store=s) == 0
    path = capsys.readouterr().out.strip().split("report: ")[-1]
    text = open(path).read()
    assert "| mistral:7b-instruct |" in text and "smoke" in text


def test_leaderboard_empty(tmp_path, capsys):
    assert cli.main(["bench", "leaderboard"], store=_store(tmp_path)) == 0
    assert "no runs yet" in capsys.readouterr().out


def test_no_traceback_without_debug(tmp_path, capsys, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(cli, "_scout_find", boom)
    rc = cli.main(["scout", "find", "--device", "pi5-8gb", "--task", "x"], hub=_hub(tmp_path), client=_down())
    err = capsys.readouterr().err
    assert rc == 1 and "kaboom" in err and "Traceback" not in err
    with pytest.raises(RuntimeError):
        cli.main(["scout", "find", "--device", "pi5-8gb", "--task", "x", "--debug"], hub=_hub(tmp_path), client=_down())


class FlakySearch(SearchAll):
    """The first search fails; the rest work."""

    def __call__(self, url):
        if "/api/models?" in url and not self.calls:
            self.calls.append(url)
            raise hub.HubError("HF Hub sent a broken response")
        return super().__call__(url)


def test_scout_notes_partial_search_failures(tmp_path, capsys):
    rc = cli.main(
        ["scout", "find", "--device", "pi5-8gb", "--task", "summarise", "--no-llm"],
        hub=_hub(tmp_path, FlakySearch()),
        client=_down(),
        store=_store(tmp_path),
    )
    out = capsys.readouterr().out
    assert rc == 0 and "note: 1 of" in out and "searches failed" in out


def test_scout_json_notes_go_to_stderr(tmp_path, capsys):
    cli.main(
        ["scout", "find", "--device", "pi5-8gb", "--task", "summarise", "--no-llm", "--json"],
        hub=_hub(tmp_path, FlakySearch()),
        client=_down(),
        store=_store(tmp_path),
    )
    cap = capsys.readouterr()
    json.loads(cap.out)
    assert "searches failed" in cap.err


def test_bench_stream_error_exit3_nothing_stored(tmp_path, capsys):
    c = ollama.Client(
        transport=FakeOllama(
            {
                ("GET", "/api/version"): {"version": "0.40.3"},
                ("GET", "/api/tags"): {"models": [{"name": "m:1b"}]},
                ("GET", "/api/ps"): {"models": []},
                ("POST", "/api/generate"): lambda b: (
                    [{"error": "out of memory"}] if b["stream"] else {"response": "OK"}
                ),
            }
        )
    )
    s = _store(tmp_path)
    rc = cli.main(["bench", "run", "--model", "m:1b", "--suite", SMOKE], client=c, store=s)
    assert rc == 3 and "out of memory" in capsys.readouterr().err
    assert s.best() == []


def test_scout_report_includes_search_notes(tmp_path, capsys):
    cli.main(
        ["scout", "find", "--device", "pi5-8gb", "--task", "summarise", "--no-llm", "--report", "md"],
        hub=_hub(tmp_path, FlakySearch()),
        client=_down(),
        store=_store(tmp_path),
    )
    path = capsys.readouterr().out.strip().split("report: ")[-1]
    assert "searches failed" in open(path).read()


QREPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"


def _sweep_client(installed):
    def generate(body):
        if not body["stream"]:
            return {"response": "OK"}
        return [{"response": "Paris"}, {"done": True, "eval_count": 5, "eval_duration": 100_000_000}]

    t = FakeOllama(
        {
            ("GET", "/api/version"): {"version": "0.40.3"},
            ("GET", "/api/ps"): {"models": []},
            ("GET", "/api/tags"): {"models": [{"name": n, "size": s} for n, s in installed]},
            ("POST", "/api/generate"): generate,
        }
    )
    return ollama.Client(transport=t)


SWEEP_INSTALLED = [("hf.co/%s:fp16" % QREPO, 3_560_416_288), ("hf.co/%s:Q4_K_M" % QREPO, 1_117_320_736)]


def test_bench_sweep_end_to_end_writes_html_report(tmp_path, capsys):
    store = _store(tmp_path)
    argv = ["bench", "sweep", "--repo", QREPO, "--quants", "F16=fp16,Q4_K_M", "--suite"]
    argv += [str(PROJECT_ROOT / "suites" / "smoke.json"), "--report", "html"]
    rc = cli.main(argv, client=_sweep_client(SWEEP_INSTALLED), store=store)
    out = capsys.readouterr().out
    assert rc == 0
    path = out.strip().splitlines()[-1].split("report: ")[1]
    page = open(path).read()
    assert "<svg" in page and "F16" in page and "Q4_K_M" in page and "69%" in page
    sweep = store.sweeps()[0]
    assert sweep.endswith("qwen2.5-1.5b-instruct-gguf") and len(store.sweep_runs(sweep)) == 2
    assert "sweep-report --sweep %s" % sweep in out


def test_bench_sweep_missing_quant_without_pull(tmp_path, capsys):
    argv = ["bench", "sweep", "--repo", QREPO, "--suite", str(PROJECT_ROOT / "suites" / "smoke.json")]
    rc = cli.main(argv, client=_sweep_client(SWEEP_INSTALLED), store=_store(tmp_path))
    assert rc == 1
    err = capsys.readouterr().err
    assert "Q8_0" in err and "--pull" in err


def test_bench_sweep_bad_quants(tmp_path, capsys):
    argv = ["bench", "sweep", "--repo", QREPO, "--quants", "Q4_K_M,Q4_K_M", "--suite"]
    argv += [str(PROJECT_ROOT / "suites" / "smoke.json")]
    rc = cli.main(argv, client=_sweep_client(SWEEP_INSTALLED), store=_store(tmp_path))
    assert rc == 1 and "twice" in capsys.readouterr().err


def test_bench_sweep_unknown_baseline(tmp_path, capsys):
    argv = ["bench", "sweep", "--repo", QREPO, "--quants", "F16=fp16,Q4_K_M", "--baseline", "Q8_0", "--suite"]
    argv += [str(PROJECT_ROOT / "suites" / "smoke.json")]
    rc = cli.main(argv, client=_sweep_client(SWEEP_INSTALLED), store=_store(tmp_path))
    assert rc == 1 and "baseline" in capsys.readouterr().err


def test_sweep_report_rebuilds_markdown(tmp_path, capsys):
    store = _store(tmp_path)
    argv = ["bench", "sweep", "--repo", QREPO, "--quants", "F16=fp16,Q4_K_M", "--suite"]
    argv += [str(PROJECT_ROOT / "suites" / "smoke.json")]
    assert cli.main(argv, client=_sweep_client(SWEEP_INSTALLED), store=store) == 0
    sweep = store.sweeps()[0]
    capsys.readouterr()
    rc = cli.main(["bench", "sweep-report", "--sweep", sweep], client=_down(), store=store)
    assert rc == 0
    path = capsys.readouterr().out.strip().split("report: ")[1]
    md = open(path).read()
    assert md.startswith("# Quantisation Lab: %s" % QREPO) and "| Q4_K_M |" in md


def test_sweep_report_unknown_id(tmp_path, capsys):
    rc = cli.main(["bench", "sweep-report", "--sweep", "nope"], client=_down(), store=_store(tmp_path))
    assert rc == 1 and "no runs for sweep nope" in capsys.readouterr().err


def test_sweep_report_without_id_and_no_sweeps_is_not_an_error(tmp_path, capsys):
    store = _store(tmp_path)
    rc = cli.main(["bench", "sweep-report"], client=_down(), store=store)
    assert rc == 0 and "no sweeps yet" in capsys.readouterr().out


def test_sweep_report_unknown_baseline(tmp_path, capsys):
    store = _store(tmp_path)
    argv = ["bench", "sweep", "--repo", QREPO, "--quants", "F16=fp16,Q4_K_M", "--suite"]
    argv += [str(PROJECT_ROOT / "suites" / "smoke.json")]
    assert cli.main(argv, client=_sweep_client(SWEEP_INSTALLED), store=store) == 0
    sweep = store.sweeps()[0]
    capsys.readouterr()
    rc = cli.main(["bench", "sweep-report", "--sweep", sweep, "--baseline", "Q8_0"], client=_down(), store=store)
    err = capsys.readouterr().err
    assert rc == 1 and "Q8_0" in err and "F16, Q4_K_M" in err


def test_sweep_report_says_when_the_first_requested_quant_is_missing(tmp_path, capsys):
    store = _store(tmp_path)
    argv = ["bench", "sweep", "--repo", QREPO, "--quants", "F16=fp16,Q4_K_M", "--suite"]
    argv += [str(PROJECT_ROOT / "suites" / "smoke.json")]
    assert cli.main(argv, client=_sweep_client(SWEEP_INSTALLED), store=store) == 0
    sweep = store.sweeps()[0]
    capsys.readouterr()
    rc = cli.main(["bench", "sweep-report", "--sweep", sweep], client=_down(), store=store)
    assert rc == 0 and "compared with F16" in capsys.readouterr().out
