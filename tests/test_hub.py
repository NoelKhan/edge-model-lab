import json
import time

import pytest

from edge_model_lab import hub


def test_detail_parses_files(hub_transport, tmp_path):
    h = hub.Hub(transport=hub_transport, cache_dir=tmp_path)
    info = h.detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    assert info.repo_id == "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
    assert info.params == 630167424
    assert info.license == "apache-2.0"
    assert info.pipeline_tag == "text-generation"
    q4 = [f for f in info.files if f.quant == "Q4_K_M"]
    assert q4 and q4[0].fmt == "gguf" and q4[0].size > 0
    assert all(f.fmt in ("gguf", "onnx", "tflite", "mlx") for f in info.files)


def test_tflite_detail(hub_transport, tmp_path):
    info = hub.Hub(transport=hub_transport, cache_dir=tmp_path).detail(
        "litert-community/MediaPipe-AudioClassifier-YAMNet"
    )
    assert [f.fmt for f in info.files] == ["tflite"]
    assert info.params is None


@pytest.mark.parametrize(
    "name,tags,fmt,quant",
    [
        ("model-q4_k_m.gguf", [], "gguf", "Q4_K_M"),
        ("x.Q8_0.gguf", [], "gguf", "Q8_0"),
        ("qwen-fp16.gguf", [], "gguf", "F16"),
        ("Llama-3.2-1B-Instruct-IQ4_XS.gguf", [], "gguf", "IQ4_XS"),
        ("onnx/model.onnx", [], "onnx", None),
        ("model.tflite", [], "tflite", None),
        ("model.safetensors", ["mlx"], "mlx", None),
        ("model.safetensors", [], None, None),
        ("README.md", [], None, None),
    ],
)
def test_classify_file(name, tags, fmt, quant):
    assert hub.classify_file(name, tags) == (fmt, quant)


def test_split_gguf_parts_are_summed():
    files = hub.build_files(
        [
            {"rfilename": "m-Q8_0-00001-of-00002.gguf", "size": 100},
            {"rfilename": "m-Q8_0-00002-of-00002.gguf", "size": 50},
            {"rfilename": "m-Q4_K_M.gguf", "size": 70},
        ],
        [],
    )
    by_q = {f.quant: f.size for f in files}
    assert by_q == {"Q8_0": 150, "Q4_K_M": 70}


def test_search_returns_ids(hub_transport, tmp_path):
    h = hub.Hub(transport=hub_transport, cache_dir=tmp_path)
    res = h.search("text-generation", "gguf", "1b")
    assert res[0]["id"] == "bartowski/Llama-3.2-1B-Instruct-GGUF"
    assert "pipeline_tag=text-generation" in hub_transport.calls[0]
    assert "sort=downloads" in hub_transport.calls[0]


def test_cache_hit_skips_transport(hub_transport, tmp_path):
    h = hub.Hub(transport=hub_transport, cache_dir=tmp_path)
    h.detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    h.detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    assert len(hub_transport.calls) == 1


def test_refresh_bypasses_cache(hub_transport, tmp_path):
    hub.Hub(transport=hub_transport, cache_dir=tmp_path).detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    hub.Hub(transport=hub_transport, cache_dir=tmp_path, refresh=True).detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    assert len(hub_transport.calls) == 2


def _offline(url):
    raise hub.HubError("offline")


def test_stale_cache_used_when_offline(hub_transport, tmp_path):
    hub.Hub(transport=hub_transport, cache_dir=tmp_path).detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    for f in tmp_path.iterdir():
        d = json.loads(f.read_text())
        d["fetched_at"] = time.time() - 10 * 86400
        f.write_text(json.dumps(d))
    h = hub.Hub(transport=_offline, cache_dir=tmp_path)
    info = h.detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    assert info.params == 630167424
    assert h.stale_note and "cached" in h.stale_note


def test_offline_no_cache_raises(tmp_path):
    with pytest.raises(hub.HubError):
        hub.Hub(transport=_offline, cache_dir=tmp_path).detail("a/b")


def test_truncated_response_retries_then_hub_error(monkeypatch):
    import http.client

    calls = []

    def urlopen(req, timeout):
        calls.append(1)
        raise http.client.IncompleteRead(b"partial", 10)

    monkeypatch.setattr(hub.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)
    with pytest.raises(hub.HubError):
        hub.urllib_transport("https://huggingface.co/api/models/a/b")
    assert len(calls) == 2


def test_onnx_external_data_added_to_model_size():
    files = hub.build_files(
        [
            {"rfilename": "onnx/decoder_model.onnx", "size": 1000},
            {"rfilename": "onnx/decoder_model.onnx_data", "size": 3_000_000_000},
            {"rfilename": "onnx/model_q4.onnx", "size": 174},
            {"rfilename": "onnx/model.onnx.data", "size": 500},
            {"rfilename": "onnx/model.onnx", "size": 10},
        ],
        [],
    )
    by_name = {f.name: f.size for f in files}
    assert by_name == {"onnx/decoder_model.onnx": 3_000_001_000, "onnx/model_q4.onnx": 174, "onnx/model.onnx": 510}


@pytest.mark.parametrize(
    "name,quant",
    [
        ("onnx/model_fp16.onnx", "F16"),
        ("onnx/model_int8.onnx", "INT8"),
        ("onnx/model_quantized.onnx", "INT8"),
        ("onnx/model_q4.onnx", "Q4"),
        ("onnx/model_q4f16.onnx", "Q4F16"),
        ("onnx/model_bnb4.onnx", "BNB4"),
        ("onnx/model.onnx", None),
    ],
)
def test_onnx_quant_labels(name, quant):
    assert hub.classify_file(name, []) == ("onnx", quant)


def test_cache_files_use_sha256_names(hub_transport, tmp_path):
    hub.Hub(transport=hub_transport, cache_dir=tmp_path).detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    names = [f.stem for f in tmp_path.iterdir()]
    assert names and all(len(n) == 64 for n in names)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/x"])
def test_transport_refuses_non_http_urls(url):
    with pytest.raises(hub.HubError, match="http"):
        hub.urllib_transport(url)


def test_cache_entry_without_timestamp_is_a_miss(hub_transport, tmp_path):
    h = hub.Hub(transport=hub_transport, cache_dir=tmp_path)
    h.detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    for f in tmp_path.iterdir():
        f.write_text(json.dumps({"data": {"broken": True}}))
    info = hub.Hub(transport=hub_transport, cache_dir=tmp_path).detail("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
    assert info.params == 630167424 and len(hub_transport.calls) == 2


def test_cache_entry_without_timestamp_not_used_offline(tmp_path):
    import hashlib

    h = hub.Hub(transport=_offline, cache_dir=tmp_path)
    url = "https://huggingface.co/api/models/a/b?blobs=true"
    (tmp_path / (hashlib.sha256(url.encode()).hexdigest() + ".json")).write_text('{"data": {"id": "a/b"}}')
    with pytest.raises(hub.HubError):
        h.detail("a/b")
