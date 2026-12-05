from datetime import datetime

import pytest

from edge_model_lab import ollama, quantlab
from edge_model_lab.leaderboard import Store
from edge_model_lab.suites import Prompt, Suite
from fakes import FakeOllama

REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
SUITE = Suite("t", "", [Prompt("p1", "say hi", None, [{"contains_any": ["hi"]}])], "abc123abc123")
DONE = {"done": True, "eval_count": 10, "eval_duration": 1_000_000_000}


def test_defaults_point_at_one_repo_with_all_five_quants():
    assert quantlab.DEFAULT_REPO == "bartowski/Qwen2.5-1.5B-Instruct-GGUF"
    qs = quantlab.parse_quants(quantlab.DEFAULT_QUANTS)
    assert [(q.label, q.tag) for q in qs] == [
        ("F16", "F16"),
        ("Q8_0", "Q8_0"),
        ("Q5_K_M", "Q5_K_M"),
        ("Q4_K_M", "Q4_K_M"),
        ("Q3_K_M", "Q3_K_M"),
    ]


def test_parse_quants_strips_spaces():
    assert quantlab.parse_quants(" Q8_0 , F16 = f16 ") == [quantlab.Quant("Q8_0", "Q8_0"), quantlab.Quant("F16", "f16")]


@pytest.mark.parametrize("spec", ["", "Q8_0,,Q4_K_M", "Q4_K_M,Q4_K_M", "=fp16", "F16="])
def test_parse_quants_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        quantlab.parse_quants(spec)


def test_model_name():
    assert quantlab.model_name(REPO, quantlab.Quant("F16", "fp16")) == "hf.co/%s:fp16" % REPO


def test_sweep_id():
    assert quantlab.sweep_id(REPO, datetime(2026, 12, 5, 14, 15, 0)) == "20261205-141500-qwen2.5-1.5b-instruct-gguf"


def _client(installed, answers=None, pull_events=None):
    """answers: model -> response text, or an Exception to stream an error chunk."""
    answers = answers or {}
    state = {"installed": list(installed)}

    def generate(body):
        a = answers.get(body["model"], "hi there")
        if not body["stream"]:
            return {"response": "OK"}
        if isinstance(a, Exception):
            return [{"error": str(a)}]
        return [{"response": a}, DONE]

    def pull(body):
        state["installed"].append(body["model"])
        return pull_events or [{"status": "pulling"}, {"status": "success"}]

    t = FakeOllama(
        {
            ("GET", "/api/version"): {"version": "0.40.3"},
            ("GET", "/api/ps"): {"models": []},
            ("GET", "/api/tags"): lambda _: {"models": [{"name": n, "size": 100} for n in state["installed"]]},
            ("POST", "/api/generate"): generate,
            ("POST", "/api/pull"): pull,
        }
    )
    return ollama.Client(transport=t), t


QS = quantlab.parse_quants("F16=fp16,Q4_K_M")
NAMES = ["hf.co/%s:fp16" % REPO, "hf.co/%s:Q4_K_M" % REPO]


def _sweep(client, store, **kw):
    kw.setdefault("log", lambda *_: None)
    return quantlab.run_sweep(client, store, REPO, QS, SUITE, sweep="sw", device_id="mac-m4-24gb", **kw)


def test_sweep_all_installed_stores_runs_with_labels(tmp_path):
    client, _ = _client(NAMES)
    store = Store(tmp_path / "lb.sqlite")
    out = _sweep(client, store)
    assert [o.error for o in out] == [None, None]
    runs = store.sweep_runs("sw")
    assert [r["quant"] for r in runs] == ["F16", "Q4_K_M"]
    assert [r["model"] for r in runs] == NAMES
    assert all(r["hf_repo"] == REPO for r in runs)


def test_sweep_missing_without_pull_raises_before_any_run(tmp_path):
    client, t = _client(NAMES[:1])
    with pytest.raises(quantlab.SweepError) as e:
        _sweep(client, Store(tmp_path / "lb.sqlite"))
    assert "Q4_K_M" in str(e.value) and "--pull" in str(e.value)
    assert not [c for c in t.calls if c[1] == "/api/generate"]


def test_sweep_pulls_missing_quants(tmp_path):
    client, t = _client([])
    out = _sweep(client, Store(tmp_path / "lb.sqlite"), pull=True)
    assert [c[2]["model"] for c in t.calls if c[1] == "/api/pull"] == NAMES
    assert [o.run_id is not None for o in out] == [True, True]


def test_sweep_pull_error_is_recorded_and_sweep_continues(tmp_path):
    client, _ = _client(NAMES[1:], pull_events=[{"error": "file does not exist"}])
    out = _sweep(client, Store(tmp_path / "lb.sqlite"), pull=True)
    assert "file does not exist" in out[0].error and out[0].run_id is None
    assert out[1].error is None and out[1].run_id is not None


def test_sweep_bench_error_is_recorded_and_sweep_continues(tmp_path):
    client, _ = _client(NAMES, answers={NAMES[0]: RuntimeError("model crashed")})
    store = Store(tmp_path / "lb.sqlite")
    out = _sweep(client, store)
    assert "model crashed" in out[0].error
    assert out[1].error is None
    assert [r["quant"] for r in store.sweep_runs("sw")] == ["Q4_K_M"]


def test_sweep_stores_size_on_disk_with_each_run(tmp_path):
    client, _ = _client(NAMES)
    store = Store(tmp_path / "lb.sqlite")
    _sweep(client, store)
    assert [r["size_bytes"] for r in store.sweep_runs("sw")] == [100, 100]


def test_parse_quants_rejects_labels_differing_only_in_case():
    with pytest.raises(ValueError):
        quantlab.parse_quants("Q4_K_M,q4_k_m")
