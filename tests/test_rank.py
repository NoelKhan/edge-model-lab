from datetime import datetime, timezone

from conftest import load_fixture
from edge_model_lab import devices, rank
from edge_model_lab.hub import parse_detail
from edge_model_lab.jobs import SearchPlan

NOW = datetime(2026, 12, 4, tzinfo=timezone.utc)
PLAN = SearchPlan(["text-generation", "summarization"], ["instruct"])
REPOS = [
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "bartowski/Llama-3.2-1B-Instruct-GGUF",
    "lmstudio-community/gemma-3-1b-it-GGUF",
    "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
]


def _infos(repos=REPOS):
    return [parse_detail(load_fixture("hf", "detail__" + r.replace("/", "__") + ".json")) for r in repos]


def test_ordering_fixture():
    kept, rejected = rank.rank(_infos(), PLAN, devices.get("pi5-8gb"), now=NOW)
    assert rejected == []
    scores = [c.score for c in kept]
    assert scores == sorted(scores, reverse=True)
    ids = [c.info.repo_id for c in kept]
    assert ids[-1] == "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
    assert all(c.fit.file.quant == "Q4_K_M" for c in kept)


def test_too_big_rejected_on_small_pi():
    kept, rejected = rank.rank(_infos(), PLAN, devices.get("pi5-4gb"), now=NOW)
    assert "TheBloke/Mistral-7B-Instruct-v0.2-GGUF" in dict(rejected)
    assert "budget 2.5 GB" in dict(rejected)["TheBloke/Mistral-7B-Instruct-v0.2-GGUF"]


def test_license_filter_and_any():
    _, rejected = rank.rank(_infos(), PLAN, devices.get("pi5-8gb"), licenses={"apache-2.0"}, now=NOW)
    assert "licence llama3.2" in dict(rejected)["bartowski/Llama-3.2-1B-Instruct-GGUF"]
    kept, _ = rank.rank(_infos(), PLAN, devices.get("pi5-8gb"), licenses=None, now=NOW)
    assert len(kept) == 4


def test_default_licenses_cover_llama_and_gemma():
    assert rank.license_ok("llama3.2", rank.DEFAULT_LICENSES)
    assert rank.license_ok("gemma", rank.DEFAULT_LICENSES)
    assert rank.license_ok("bsd-3-clause", rank.DEFAULT_LICENSES)
    assert not rank.license_ok("cc-by-nc-4.0", rank.DEFAULT_LICENSES)
    assert not rank.license_ok(None, rank.DEFAULT_LICENSES)


def test_gated_rejected():
    infos = _infos(REPOS[:1])
    infos[0].gated = True
    kept, rejected = rank.rank(infos, PLAN, devices.get("pi5-8gb"), now=NOW)
    assert kept == [] and "gated" in rejected[0][1]
    kept, _ = rank.rank(infos, PLAN, devices.get("pi5-8gb"), allow_gated=True, now=NOW)
    assert len(kept) == 1


def test_measured_ranks_above_equal_unmeasured():
    a, b = _infos(REPOS[:1]) * 2
    b = parse_detail(load_fixture("hf", "detail__Qwen__Qwen2.5-0.5B-Instruct-GGUF.json"))
    b.repo_id = "copy/of-qwen"
    measured = {"copy/of-qwen": {"model": "hf.co/copy/of-qwen:Q4_K_M", "tok_s": 41.0, "score": 0.83}}
    kept, _ = rank.rank([a, b], PLAN, devices.get("pi5-8gb"), measured_lookup=measured.get, now=NOW)
    assert kept[0].info.repo_id == "copy/of-qwen"
    assert kept[0].measured["tok_s"] == 41.0
    assert any("benched: 41 tok/s" in r for r in kept[0].reasons)


def test_reasons_mention_quant_ram_license_downloads():
    kept, _ = rank.rank(_infos(REPOS[:1]), PLAN, devices.get("pi5-8gb"), now=NOW)
    text = " | ".join(kept[0].reasons)
    assert "Q4_K_M" in text and "of 6.0 GB" in text and "apache-2.0" in text and "639k downloads" in text


def test_params_over_hint_penalised():
    big = SearchPlan(["text-generation"], [], max_params_hint=1_000_000_000)
    kept, _ = rank.rank(_infos(), big, devices.get("mac-m4-24gb"), now=NOW)
    mistral = [c for c in kept if c.info.repo_id.startswith("TheBloke")][0]
    assert any("larger than" in r for r in mistral.reasons)
    assert kept[-1] is mistral


def test_low_measured_score_gets_no_bonus():
    info = _infos(REPOS[:1])[0]
    fr = rank.fit.best_file(info, devices.get("pi5-8gb"))
    plain, _ = rank.score(info, fr, PLAN, devices.get("pi5-8gb"), None, NOW)
    low, reasons = rank.score(info, fr, PLAN, devices.get("pi5-8gb"), {"tok_s": 10.0, "score": 0.4}, NOW)
    assert low == plain
    assert any("score 0.40" in r for r in reasons)


def _cand(filename, quant):
    from edge_model_lab import fit
    from edge_model_lab.hub import FileInfo, ModelInfo

    info = ModelInfo("org/Repo-GGUF", "text-generation", "apache-2.0", False, 1, None, None)
    return rank.Candidate(info, fit.FitResult(FileInfo(filename, 1, "gguf", quant), 1, 0.5), 50.0)


def test_ollama_ref_uses_the_quant_tag():
    assert _cand("Repo-f16.gguf", "F16").ollama_ref == "hf.co/org/Repo-GGUF:F16"
    assert _cand("repo-q4_k_m.gguf", "Q4_K_M").ollama_ref == "hf.co/org/Repo-GGUF:Q4_K_M"


def test_no_ollama_ref_for_files_spelled_fp16():
    # Hugging Face's Ollama endpoint refuses `fp16` as a tag and `F16` doesn't match the file.
    assert _cand("qwen2.5-1.5b-instruct-fp16.gguf", "F16").ollama_ref is None
