import pytest

from edge_model_lab import leaderboard
from edge_model_lab.bench import PromptResult, RunResult


def _run(model="m", score=0.5, tok=10.0, device="mac-m4-24gb", suite="smoke", hf_repo=None):
    res = [PromptResult("p1", 100.0, tok, 20, "x", score, [])]
    return RunResult(
        model, device, suite, "h", res, tok, 100.0, 900.0, score, "0.40.3", hf_repo, None, "2026-12-04T10:00:00Z"
    )


def test_store_roundtrip_and_best(tmp_path):
    s = leaderboard.Store(tmp_path / "lb.sqlite")
    s.add(_run(score=0.5, tok=10))
    s.add(_run(score=0.9, tok=5))
    s.add(_run(score=0.9, tok=8))
    s.add(_run(model="other", score=0.2))
    rows = s.best()
    assert [r["model"] for r in rows] == ["m", "other"]
    assert rows[0]["score"] == 0.9 and rows[0]["tok_s"] == 8 and rows[0]["runs"] == 3


def test_best_filters(tmp_path):
    s = leaderboard.Store(tmp_path / "lb.sqlite")
    s.add(_run(device="pi5-8gb"))
    s.add(_run(suite="call-sheet"))
    assert len(s.best(device="pi5-8gb")) == 1
    assert s.best(suite="call-sheet")[0]["suite"] == "call-sheet"


def test_results_stored(tmp_path):
    s = leaderboard.Store(tmp_path / "lb.sqlite")
    rid = s.add(_run())
    assert s.results(rid)[0]["prompt_id"] == "p1"


def test_measured_for_by_repo_and_name(tmp_path):
    s = leaderboard.Store(tmp_path / "lb.sqlite")
    s.add(_run(model="hf.co/a/b:Q4_K_M", hf_repo="a/b", score=0.8, tok=41))
    s.add(_run(model="mistral:7b-instruct", score=0.7))
    assert s.measured_for("mac-m4-24gb", "a/b")["tok_s"] == 41
    assert s.measured_for("mac-m4-24gb", "mistral:7b-instruct")["score"] == 0.7
    assert s.measured_for("pi5-8gb", "a/b") is None


def test_default_path_in_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("EML_DATA_DIR", str(tmp_path))
    leaderboard.Store().add(_run())
    assert (tmp_path / "leaderboard.sqlite").exists()


def _hrun(hash_, score):
    r = _run(score=score)
    r.suite_hash = hash_
    return r


def test_edited_suite_versions_kept_apart(tmp_path):
    s = leaderboard.Store(tmp_path / "lb.sqlite")
    s.add(_hrun("aaaaaaaaaaaa", 0.9))
    s.add(_hrun("bbbbbbbbbbbb", 0.4))
    rows = s.best()
    assert sorted(r["score"] for r in rows) == [0.4, 0.9]
    assert {r["suite_label"] for r in rows} == {"smoke@aaaaaa", "smoke@bbbbbb"}


def test_single_suite_version_label_is_plain(tmp_path):
    s = leaderboard.Store(tmp_path / "lb.sqlite")
    s.add(_run())
    assert s.best()[0]["suite_label"] == "smoke"


def test_connections_are_closed(tmp_path, monkeypatch):
    import sqlite3

    opened = []
    real = sqlite3.connect

    def tracking(*a, **k):
        c = real(*a, **k)
        opened.append(c)
        return c

    monkeypatch.setattr(leaderboard.sqlite3, "connect", tracking)
    s = leaderboard.Store(tmp_path / "lb.sqlite")
    rid = s.add(_run())
    s.best()
    s.results(rid)
    assert opened
    for c in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            c.execute("SELECT 1")


def test_add_with_sweep_and_read_back(tmp_path):
    s = leaderboard.Store(tmp_path / "lb.sqlite")
    a = s.add(_run(model="q8"), sweep="sw1")
    s.add(_run(model="other"))
    b = s.add(_run(model="q4", score=0.4), sweep="sw1")
    runs = s.sweep_runs("sw1")
    assert [r["id"] for r in runs] == [a, b]
    assert runs[1]["model"] == "q4" and runs[1]["sweep"] == "sw1"
    assert runs[0]["results"][0]["prompt_id"] == "p1"


def test_old_db_without_sweep_column_is_migrated(tmp_path):
    import sqlite3

    p = tmp_path / "old.sqlite"
    c = sqlite3.connect(str(p))
    c.executescript(leaderboard.SCHEMA)
    c.execute(
        "INSERT INTO runs (ts, device, backend, model, suite, suite_hash, prompts) VALUES ('t','d','ollama','m','s','h',1)"
    )
    c.commit()
    c.close()
    cols = [r[1] for r in sqlite3.connect(str(p)).execute("PRAGMA table_info(runs)")]
    assert "sweep" not in cols
    s = leaderboard.Store(p)
    s.add(_run(), sweep="new")
    assert sorted(r["model"] for r in s.best()) == ["m", "m"]  # old row kept, new row added
    assert s.sweeps() == ["new"]


def test_sweeps_lists_distinct_ids(tmp_path):
    s = leaderboard.Store(tmp_path / "lb.sqlite")
    s.add(_run(), sweep="a")
    s.add(_run(), sweep="a")
    s.add(_run(), sweep="b")
    s.add(_run())
    assert s.sweeps() == ["a", "b"]
