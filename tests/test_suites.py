import json

import pytest

from edge_model_lab import suites
from edge_model_lab.paths import PROJECT_ROOT


def _write(tmp_path, d):
    p = tmp_path / "s.json"
    p.write_text(json.dumps(d))
    return p


GOOD = {"name": "t", "description": "d", "prompts": [{"id": "p1", "prompt": "hi", "checks": [{"max_words": 3}]}]}


def test_suite_load_and_hash_stable(tmp_path):
    a = suites.load(_write(tmp_path, GOOD))
    b = suites.load(_write(tmp_path, GOOD))
    assert a.name == "t" and a.prompts[0].id == "p1" and a.prompts[0].system is None
    assert a.hash == b.hash and len(a.hash) == 12


def test_shipped_suites_load():
    for f in ("smoke.json", "call-sheet.json"):
        s = suites.load(PROJECT_ROOT / "suites" / f)
        assert s.prompts and all(p.checks for p in s.prompts)


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "x"},
        {"name": "x", "prompts": [{"id": "a"}]},
        {"name": "x", "prompts": [{"id": "a", "prompt": "p", "checks": [{"sparkle": 1}]}]},
        {"name": "x", "prompts": [{"id": "a", "prompt": "p", "checks": [{"max_words": 1, "regex": "a"}]}]},
        {"name": "x", "prompts": [{"id": "a", "prompt": "p"}, {"id": "a", "prompt": "q"}]},
        {"name": "x", "prompts": [{"id": "a", "prompt": "p", "checks": [{"contains_any": "Paris"}]}]},
        {"name": "x", "prompts": [{"id": "a", "prompt": "p", "checks": [{"not_contains": [1]}]}]},
        {"name": "x", "prompts": [{"id": "a", "prompt": "p", "checks": [{"regex": "(unclosed"}]}]},
        {"name": "x", "prompts": [{"id": "a", "prompt": "p", "checks": [{"max_words": "ten"}]}]},
        {"name": "x", "prompts": [{"id": "a", "prompt": "p", "checks": [{"max_words": True}]}]},
        {"name": "x", "prompts": [{"id": "a", "prompt": "p", "checks": [{"json_valid": "yes"}]}]},
    ],
)
def test_bad_suite_errors(tmp_path, bad):
    with pytest.raises(suites.SuiteError):
        suites.load(_write(tmp_path, bad))


def test_not_json_errors(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{nope")
    with pytest.raises(suites.SuiteError):
        suites.load(p)


@pytest.mark.parametrize(
    "check,text,ok",
    [
        ({"contains_any": ["6:30", "6.30"]}, "Call time is 6.30am", True),
        ({"contains_any": ["6:30"]}, "Call time is 7am", False),
        ({"contains_all": ["Lot B", "Dana"]}, "dana parks at lot b", True),
        ({"contains_all": ["Lot B", "Dana"]}, "Dana parks", False),
        ({"not_contains": ["As an AI"]}, "as an ai model", False),
        ({"not_contains": ["As an AI"]}, "Sure.", True),
        ({"regex": r"\b\d{1,2}[:.]\d{2}\b"}, "at 06:30", True),
        ({"regex": r"^\d+$"}, "12a", False),
        ({"max_words": 3}, "one two three", True),
        ({"max_words": 3}, "one two three four", False),
        ({"json_valid": True}, '{"a": 1}', True),
        ({"json_valid": True}, '```json\n{"a": 1}\n```', True),
        ({"json_valid": True}, "{a: 1}", False),
    ],
)
def test_each_check(check, text, ok):
    score, failed = suites.score_response(text, [check])
    assert score == (1.0 if ok else 0.0)
    assert failed == ([] if ok else [next(iter(check))])


def test_score_fraction():
    score, failed = suites.score_response("hello world", [{"contains_any": ["hello"]}, {"max_words": 1}])
    assert score == 0.5 and failed == ["max_words"]


def test_no_checks_scores_one():
    assert suites.score_response("x", []) == (1.0, [])
