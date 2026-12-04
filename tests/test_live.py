"""Opt-in end-to-end bench against a real Ollama. Run with EML_LIVE=1 (ci/run.sh live stage does)."""

import os

import pytest

from edge_model_lab import cli, leaderboard
from edge_model_lab.paths import PROJECT_ROOT

pytestmark = pytest.mark.skipif(os.environ.get("EML_LIVE") != "1", reason="set EML_LIVE=1 to run against Ollama")
MODEL = os.environ.get("EML_LIVE_MODEL", "mistral:7b-instruct")


def test_live_smoke_bench(tmp_path):
    store = leaderboard.Store(tmp_path / "lb.sqlite")
    rc = cli.main(
        ["bench", "run", "--model", MODEL, "--suite", str(PROJECT_ROOT / "suites" / "smoke.json")], store=store
    )
    assert rc == 0
    row = store.best()[0]
    assert row["model"] == MODEL
    assert row["tok_s"] > 0
    assert row["ttft_ms"] is not None and row["ttft_ms"] > 0
    assert row["peak_ram_mb"] and row["peak_ram_mb"] > 100
