import io

from edge_model_lab import ollama
from fakes import FakeOllama


def test_iter_ndjson_skips_blank_lines():
    raw = io.BytesIO(b'{"response":"Hel"}\n\n{"response":"lo","done":true}\n')
    assert [c["response"] for c in ollama.iter_ndjson(raw)] == ["Hel", "lo"]


def test_available_true_and_version():
    c = ollama.Client(transport=FakeOllama({("GET", "/api/version"): {"version": "0.40.3"}}))
    assert c.available() is True
    assert c.version() == "0.40.3"


def test_unreachable_available_false():
    assert ollama.Client(transport=FakeOllama(down=True)).available() is False


def test_tags_lists_model_names():
    c = ollama.Client(
        transport=FakeOllama(
            {("GET", "/api/tags"): {"models": [{"name": "mistral:7b-instruct"}, {"name": "m:latest"}]}}
        )
    )
    assert c.tags() == ["mistral:7b-instruct", "m:latest"]


def test_generate_stream_yields_chunks():
    t = FakeOllama({("POST", "/api/generate"): [{"response": "a"}, {"response": "b", "done": True}]})
    chunks = list(ollama.Client(transport=t).generate("m", "hi", stream=True, options={"seed": 42}))
    assert [c["response"] for c in chunks] == ["a", "b"]
    method, path, body, stream = t.calls[0]
    assert body["model"] == "m" and body["stream"] is True and body["options"] == {"seed": 42}


def test_ps_lists_running_models():
    c = ollama.Client(transport=FakeOllama({("GET", "/api/ps"): {"models": [{"name": "m", "size": 5}]}}))
    assert c.ps() == [{"name": "m", "size": 5}]


def test_client_refuses_non_http_base_url():
    import pytest

    with pytest.raises(ollama.OllamaError, match="http"):
        ollama.Client("file:///etc")
