import json

import pytest

from edge_model_lab import jobs, ollama
from fakes import FakeOllama


def test_keyword_summarise():
    p = jobs.keyword_plan("summarise call-sheets")
    assert "text-generation" in p.pipeline_tags and "summarization" in p.pipeline_tags
    assert p.source == "keyword"


def test_keyword_wake_word():
    assert jobs.keyword_plan("wake word detection").pipeline_tags[0] == "audio-classification"


def test_keyword_caption():
    assert "image-to-text" in jobs.keyword_plan("caption video from a camera").pipeline_tags


def test_keyword_transcribe():
    assert jobs.keyword_plan("transcribe self-tapes").pipeline_tags[0] == "automatic-speech-recognition"


def test_unknown_job_defaults_text_generation():
    p = jobs.keyword_plan("zorp the blibbet")
    assert p.pipeline_tags == ["text-generation"]


def test_max_params_hint_from_text():
    assert jobs.keyword_plan("chat model under 3B").max_params_hint == 3_000_000_000
    assert jobs.keyword_plan("chat model, 500M max").max_params_hint == 500_000_000


def _llm(reply):
    return ollama.Client(
        transport=FakeOllama(
            {
                ("GET", "/api/version"): {"version": "0.40.3"},
                ("POST", "/api/generate"): {"response": reply, "done": True},
            }
        )
    )


def test_llm_plan_merged():
    reply = json.dumps(
        {"pipeline_tags": ["text-generation"], "search_terms": ["instruct"], "max_params_hint": 3000000000}
    )
    p = jobs.plan("summarise call-sheets", client=_llm(reply))
    assert p.source == "keyword+llm"
    assert "instruct" in p.search_terms
    assert "summarization" in p.pipeline_tags
    assert p.max_params_hint == 3_000_000_000


def test_llm_bad_json_falls_back():
    p = jobs.plan("summarise call-sheets", client=_llm("sure! here you go"))
    assert p.source == "keyword"
    assert p.note and "keyword" in p.note


def test_llm_unknown_tags_dropped():
    reply = json.dumps({"pipeline_tags": ["make-coffee", "summarization"], "search_terms": []})
    p = jobs.plan("summarise call-sheets", client=_llm(reply))
    assert "make-coffee" not in p.pipeline_tags
    assert set(p.pipeline_tags) <= jobs.ALLOWED_TAGS


def test_llm_unavailable_falls_back():
    c = ollama.Client(transport=FakeOllama(down=True))
    p = jobs.plan("summarise call-sheets", client=c)
    assert p.source == "keyword" and "Ollama" in p.note


def test_no_llm_flag_skips_client():
    t = FakeOllama(down=True)
    p = jobs.plan("summarise", client=ollama.Client(transport=t), use_llm=False)
    assert p.source == "keyword" and p.note is None and t.calls == []


@pytest.mark.parametrize(
    "reply",
    [
        '{"pipeline_tags": 5, "search_terms": []}',
        '{"pipeline_tags": ["text-generation"], "search_terms": "instruct", "max_params_hint": Infinity}',
        '{"pipeline_tags": null, "search_terms": {"a": 1}}',
        "[1, 2, 3]",
    ],
)
def test_llm_wrong_types_never_crash(reply):
    p = jobs.plan("summarise call-sheets", client=_llm(reply))
    assert "summarization" in p.pipeline_tags
    assert all(len(t) > 1 for t in p.search_terms)


def test_llm_string_terms_not_split_into_letters():
    p = jobs.plan("summarise", client=_llm('{"pipeline_tags": ["text-generation"], "search_terms": "instruct"}'))
    assert "i" not in p.search_terms


@pytest.mark.parametrize("hint", ["true", "5", "-3", "1e400", '"3B"'])
def test_llm_bad_hint_ignored(hint):
    reply = '{"pipeline_tags": ["text-generation"], "search_terms": ["chat"], "max_params_hint": %s}' % hint
    assert jobs.plan("summarise", client=_llm(reply)).max_params_hint is None
