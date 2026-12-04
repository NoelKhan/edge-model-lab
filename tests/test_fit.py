from dataclasses import replace

import pytest

from edge_model_lab import devices, fit
from edge_model_lab.hub import FileInfo, ModelInfo

GIB = 1024**3


def _info(files, params=1_000_000_000, tag="text-generation"):
    return ModelInfo("o/m", tag, "apache-2.0", False, 1000, "2026-01-01T00:00:00.000Z", params, files, [])


def test_estimate_formula():
    mac = devices.get("mac-m4-24gb")
    f = FileInfo("m-Q4_K_M.gguf", GIB, "gguf", "Q4_K_M")
    assert fit.estimate_bytes(f, 1_000_000_000, mac) == pytest.approx(1.1 * GIB + 0.4 * GIB + 0.1 * GIB, abs=1)


def test_tflite_no_overhead():
    esp = devices.get("esp32-s3-8mb")
    f = FileInfo("yamnet.tflite", 1_000_000, "tflite", None)
    assert fit.estimate_bytes(f, None, esp) == pytest.approx(1_100_000, abs=1)


def test_unknown_params_kv_zero():
    pi = devices.get("pi5-8gb")
    f = FileInfo("m.gguf", GIB, "gguf", None)
    assert fit.estimate_bytes(f, None, pi) == pytest.approx(1.5 * GIB, abs=1)


def test_unknown_params_still_fits():
    pi = devices.get("pi5-8gb")
    r = fit.best_file(_info([FileInfo("m-Q4_K_M.gguf", GIB, "gguf", "Q4_K_M")], params=None), pi)
    assert r is not None and r.file.quant == "Q4_K_M"


def test_prefers_quant_when_fits():
    pi = devices.get("pi5-8gb")
    info = _info([FileInfo("m-Q8_0.gguf", 2 * GIB, "gguf", "Q8_0"), FileInfo("m-Q4_K_M.gguf", GIB, "gguf", "Q4_K_M")])
    r = fit.best_file(info, pi)
    assert r.file.quant == "Q4_K_M"
    assert 0 < r.headroom < 1


def test_largest_when_no_pref():
    pi = replace(devices.get("pi5-8gb"), prefer_quant=None)
    info = _info([FileInfo("m-Q8_0.gguf", 2 * GIB, "gguf", "Q8_0"), FileInfo("m-Q4_K_M.gguf", GIB, "gguf", "Q4_K_M")])
    assert fit.best_file(info, pi).file.quant == "Q8_0"


def test_skips_unsupported_format():
    esp = devices.get("esp32-s3-8mb")
    info = _info([FileInfo("m.gguf", 1000, "gguf", None)], tag="audio-classification")
    assert fit.best_file(info, esp) is None
    assert "no tflite" in fit.reject_reason(info, esp)


def test_nothing_fits_reason():
    pi = devices.get("pi5-4gb")
    info = _info([FileInfo("m-Q4_K_M.gguf", int(6 * GIB), "gguf", "Q4_K_M")], params=7_000_000_000)
    assert fit.best_file(info, pi) is None
    assert fit.reject_reason(info, pi) == "smallest file needs 7.7 GB, budget 2.5 GB"


def test_unknown_sizes_reason():
    pi = devices.get("pi5-8gb")
    info = _info([FileInfo("m.gguf", None, "gguf", None)])
    assert "size" in fit.reject_reason(info, pi)


def test_esp32_rejects_llm_tag():
    esp = devices.get("esp32-s3-8mb")
    info = _info([FileInfo("m.tflite", 1000, "tflite", None)], tag="text-generation")
    assert "text-generation" in fit.reject_reason(info, esp)


def test_fitting_model_has_no_reject_reason():
    pi = devices.get("pi5-8gb")
    assert fit.reject_reason(_info([FileInfo("m-Q4_K_M.gguf", GIB, "gguf", "Q4_K_M")]), pi) is None
