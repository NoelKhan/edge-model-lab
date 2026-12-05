from datetime import datetime, timezone

from edge_model_lab import devices, rank, report
from edge_model_lab.jobs import SearchPlan
from test_rank import _infos

PLAN = SearchPlan(["text-generation"], ["instruct"], note="Ollama not running; used the keyword plan")


def _cands():
    kept, _ = rank.rank(_infos(), PLAN, devices.get("pi5-8gb"), now=datetime(2026, 12, 4, tzinfo=timezone.utc))
    return kept


def test_shortlist_table_has_columns():
    t = report.shortlist_table(_cands())
    assert "repo" in t.splitlines()[0] and "est RAM" in t and "Q4_K_M" in t


def test_shortlist_markdown():
    md = report.shortlist_markdown(_cands(), devices.get("pi5-8gb"), PLAN)
    assert md.startswith("# Model Scout")
    assert "Raspberry Pi 5, 8 GB" in md and "keyword plan" in md
    assert "hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M" in md


def test_html_escapes():
    c = _cands()[:1]
    c[0].reasons.append("<script>alert(1)</script>")
    html = report.shortlist_html(c, devices.get("pi5-8gb"), PLAN)
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    rows = [
        {
            "model": "<b>x</b>",
            "device": "d",
            "suite": "s",
            "score": 1.0,
            "tok_s": 1.0,
            "ttft_ms": None,
            "peak_ram_mb": None,
            "runs": 1,
            "quant": None,
            "hf_repo": None,
            "ts": "t",
        }
    ]
    assert "&lt;b&gt;" in report.leaderboard_html(rows) and "<b>x" not in report.leaderboard_html(rows)
    assert "http" not in report.leaderboard_html(rows).replace("http-equiv", "")


def test_leaderboard_table_handles_missing_numbers():
    rows = [
        {
            "model": "m",
            "device": "d",
            "suite": "s",
            "score": 0.5,
            "tok_s": 12.345,
            "ttft_ms": None,
            "peak_ram_mb": None,
            "runs": 2,
            "quant": None,
            "hf_repo": None,
            "ts": "t",
        }
    ]
    t = report.leaderboard_table(rows)
    assert "12.3" in t and "-" in t


def test_html_report_includes_extra_notes():
    html = report.shortlist_html(_cands()[:1], devices.get("pi5-8gb"), PLAN, notes=["using results cached at X"])
    assert "cached at X" in html


def test_leaderboard_shows_suite_version_when_suite_changed():
    rows = [
        {
            "model": "m",
            "device": "d",
            "suite": "s",
            "suite_label": "s@abc123",
            "score": 1.0,
            "tok_s": 1.0,
            "ttft_ms": None,
            "peak_ram_mb": None,
            "runs": 1,
            "quant": None,
            "hf_repo": None,
            "ts": "t",
        }
    ]
    assert "s@abc123" in report.leaderboard_table(rows)
