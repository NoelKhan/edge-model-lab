import itertools

import pytest

from edge_model_lab import bench, ollama
from edge_model_lab.suites import Prompt, Suite
from fakes import FakeOllama

SUITE = Suite(
    "t", "", [Prompt("p1", "say hi", None, [{"contains_any": ["hi"]}]), Prompt("p2", "count", None, [])], "abc123abc123"
)
STREAM = [
    {"response": ""},
    {"response": "hi "},
    {"response": "there"},
    {"done": True, "eval_count": 50, "eval_duration": 1_000_000_000},
]


def _clock():
    c = itertools.count(0, 0.25)
    return lambda: next(c)


def _client(stream=STREAM, ps_sizes=(1e9, 2e9)):
    sizes = iter(ps_sizes)
    last = {"v": ps_sizes[0]}

    def ps(_):
        last["v"] = next(sizes, last["v"])
        return {"models": [{"name": "m:1b", "model": "m:1b", "size": int(last["v"])}]}

    t = FakeOllama(
        {
            ("GET", "/api/version"): {"version": "0.40.3"},
            ("GET", "/api/ps"): ps,
            ("POST", "/api/generate"): lambda body: (
                (stream() if callable(stream) else list(stream)) if body["stream"] else {"response": "OK"}
            ),
        }
    )
    return ollama.Client(transport=t), t


def test_bench_metrics_from_stream():
    now = {"t": 0.0}

    def timed_stream():
        for i, chunk in enumerate(STREAM):
            now["t"] = 0.25 * (i + 1)  # empty chunk at 0.25 s, first text at 0.5 s
            yield chunk
        now["t"] = 0.0

    c, _ = _client(stream=timed_stream)
    r = bench.run(c, "m:1b", SUITE, clock=lambda: now["t"], poll_interval=0.01, repeats=1)
    p1 = r.results[0]
    assert p1.ttft_ms == pytest.approx(500.0)
    assert p1.tok_s == pytest.approx(50.0)
    assert p1.response == "hi there" and p1.score == 1.0
    assert r.score == 1.0 and r.tok_s_median == pytest.approx(50.0)
    assert r.ollama_version == "0.40.3" and r.device == "mac-m4-24gb" and r.suite_hash == "abc123abc123"


def test_peak_ram_from_ps():
    c, _ = _client(ps_sizes=(1e9, 2e9))
    r = bench.run(c, "m:1b", SUITE, clock=_clock(), poll_interval=0.01)
    assert r.peak_ram_mb == pytest.approx(1907.3, abs=0.1)


def test_warmup_excluded_and_options_fixed():
    c, t = _client()
    bench.run(c, "m:1b", SUITE, clock=_clock(), poll_interval=0.01)
    gens = [b for (m, p, b, s) in t.calls if p == "/api/generate"]
    assert gens[0]["stream"] is False  # warm-up
    assert len(gens) == 1 + len(SUITE.prompts)
    assert gens[1]["options"] == {"temperature": 0, "seed": 42, "num_ctx": 2048}


def test_cold_skips_warmup():
    c, t = _client()
    bench.run(c, "m:1b", SUITE, clock=_clock(), poll_interval=0.01, cold=True)
    gens = [b for (m, p, b, s) in t.calls if p == "/api/generate"]
    assert all(g["stream"] for g in gens)


def test_repeats_multiply_results():
    c, _ = _client()
    r = bench.run(c, "m:1b", SUITE, clock=_clock(), poll_interval=0.01, repeats=2)
    assert len(r.results) == 4


def test_empty_stream():
    c, _ = _client(stream=[{"done": True, "eval_count": 0, "eval_duration": 0}])
    r = bench.run(c, "m:1b", SUITE, clock=_clock(), poll_interval=0.01)
    assert r.results[0].ttft_ms is None and r.results[0].tok_s == 0
    assert r.results[0].score == 0.0  # "hi" missing
    assert r.ttft_ms_median is None


def test_hf_repo_from_model():
    assert bench.hf_repo_from_model("hf.co/a/b:Q4_K_M") == ("a/b", "Q4_K_M")
    assert bench.hf_repo_from_model("huggingface.co/a/b") == ("a/b", None)
    assert bench.hf_repo_from_model("mistral:7b-instruct") == (None, None)


def test_run_records_hf_repo():
    c, _ = _client()
    r = bench.run(c, "hf.co/a/b:Q4_K_M", SUITE, clock=_clock(), poll_interval=0.01)
    assert (r.hf_repo, r.quant) == ("a/b", "Q4_K_M")


def test_error_chunk_mid_stream_raises():
    c, _ = _client(stream=[{"response": "hi"}, {"error": "model runner has unexpectedly stopped"}])
    with pytest.raises(ollama.OllamaError, match="runner"):
        bench.run(c, "m:1b", SUITE, clock=_clock(), poll_interval=0.01)


def test_stream_without_done_raises():
    c, _ = _client(stream=[{"response": "hi"}])
    with pytest.raises(ollama.OllamaError, match="ended early"):
        bench.run(c, "m:1b", SUITE, clock=_clock(), poll_interval=0.01)


def test_peak_ram_for_untagged_model_name():
    def ps(_):
        return {"models": [{"name": "m:latest", "model": "m:latest", "size": 3 * 1024**3}]}

    t = FakeOllama(
        {
            ("GET", "/api/version"): {"version": "0.40.3"},
            ("GET", "/api/ps"): ps,
            ("POST", "/api/generate"): lambda body: list(STREAM) if body["stream"] else {"response": "OK"},
        }
    )
    r = bench.run(ollama.Client(transport=t), "m", SUITE, clock=_clock(), poll_interval=0.01)
    assert r.peak_ram_mb == pytest.approx(3072.0)


def test_peak_ram_matches_model_name_ignoring_case():
    t = FakeOllama(
        {
            ("GET", "/api/version"): {"version": "0.40.3"},
            ("GET", "/api/ps"): {"models": [{"name": "hf.co/qwen/x-gguf:q4_k_m", "size": 2 * bench.MIB}]},
            ("POST", "/api/generate"): lambda body: list(STREAM) if body["stream"] else {"response": "OK"},
        }
    )
    res = bench.run(ollama.Client(transport=t), "hf.co/Qwen/X-GGUF:Q4_K_M", SUITE, clock=_clock(), poll_interval=0.01)
    assert res.peak_ram_mb == 2.0
