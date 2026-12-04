import json

import pytest

from edge_model_lab import devices

GIB = 1024**3


def test_builtin_profiles():
    d = devices.load()
    assert set(d) >= {"mac-m4-24gb", "pi5-8gb", "pi5-4gb", "esp32-s3-8mb"}
    assert d["mac-m4-24gb"].budget_bytes == 16 * GIB
    assert d["mac-m4-24gb"].formats == ("gguf", "mlx", "onnx")
    assert d["pi5-8gb"].budget_bytes == 6 * GIB
    assert d["pi5-4gb"].budget_bytes == int(2.5 * GIB)
    assert d["pi5-8gb"].formats == ("gguf", "onnx", "tflite")
    esp = d["esp32-s3-8mb"]
    assert esp.budget_bytes == 4 * 1024**2
    assert esp.formats == ("tflite",)
    assert esp.overhead_bytes == 0
    assert "text-generation" not in esp.allowed_tags
    assert "audio-classification" in esp.allowed_tags


def test_user_profile_overrides(tmp_path):
    (tmp_path / "small-pi.json").write_text(
        json.dumps({"id": "pi5-4gb", "name": "Pi 5 4GB (tight)", "budget_gb": 2.0, "formats": ["gguf"]})
    )
    d = devices.load(extra_dir=tmp_path)
    assert d["pi5-4gb"].budget_bytes == 2 * GIB
    assert d["pi5-4gb"].formats == ("gguf",)
    assert d["pi5-8gb"].budget_bytes == 6 * GIB


def test_unknown_device():
    with pytest.raises(devices.UnknownDevice):
        devices.get("toaster")
