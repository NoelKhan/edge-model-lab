"""Turn a free-text job into a Hub search plan (keyword map, optionally helped by a local model)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import List, Optional

from .ollama import Client, OllamaError

ALLOWED_TAGS = {
    "text-generation",
    "text2text-generation",
    "summarization",
    "translation",
    "question-answering",
    "text-classification",
    "token-classification",
    "zero-shot-classification",
    "feature-extraction",
    "sentence-similarity",
    "automatic-speech-recognition",
    "audio-classification",
    "text-to-speech",
    "image-classification",
    "object-detection",
    "image-segmentation",
    "image-to-text",
    "image-text-to-text",
}

# (pattern, pipeline tags, extra search terms). First match leads; later matches add.
KEYWORDS = [
    (r"wake ?word|hot ?word|keyword|voice command|spoken command", ["audio-classification"], []),
    (r"transcri|speech[- ]to[- ]text|\bstt\b|dictat|subtitl", ["automatic-speech-recognition"], ["whisper"]),
    (r"text[- ]to[- ]speech|\btts\b|read aloud|voice over", ["text-to-speech"], []),
    (
        r"caption|describe (the |an? )?(image|photo|picture|video|camera|scene)",
        ["image-to-text", "image-text-to-text"],
        [],
    ),
    (r"detect|object|people count|person count", ["object-detection"], []),
    (r"classify (images?|photos?)|image classif", ["image-classification"], []),
    (r"summar|digest|tl;?dr|condense", ["text-generation", "summarization"], ["instruct"]),
    (r"translat", ["translation", "text-generation"], []),
    (r"sentiment|classif|categori[sz]e|triage", ["text-classification", "zero-shot-classification"], []),
    (r"embed|semantic search|retriev|similar", ["feature-extraction", "sentence-similarity"], []),
    (r"extract|\bner\b|entit|parse|structured", ["text-generation", "token-classification"], ["instruct"]),
    (r"\bcode\b|coding|program", ["text-generation"], ["coder"]),
    (r"chat|assistant|answer|question|q&a|explain|write|draft", ["text-generation"], ["instruct"]),
]

LLM_PROMPT = """You map a job description to Hugging Face Hub search settings for small on-device models.
Reply with JSON only: {"pipeline_tags": [...], "search_terms": [...], "max_params_hint": int or null}.
pipeline_tags must come from this list: %s.
search_terms: at most 3 short words to put in a model-name search (e.g. "instruct", "whisper", "yamnet").
Job: %s"""


@dataclass
class SearchPlan:
    pipeline_tags: List[str]
    search_terms: List[str] = field(default_factory=list)
    max_params_hint: Optional[int] = None
    source: str = "keyword"
    note: Optional[str] = None


def _dedupe(xs):
    out = []
    for x in xs:
        if x and x not in out:
            out.append(x)
    return out


def _params_hint(text: str) -> Optional[int]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*([bm])\b", text.lower())
    if not m:
        return None
    return int(float(m.group(1)) * (1e9 if m.group(2) == "b" else 1e6))


def keyword_plan(text: str) -> SearchPlan:
    low = text.lower()
    tags: List[str] = []
    terms: List[str] = []
    for pattern, t, s in KEYWORDS:
        if re.search(pattern, low):
            tags += t
            terms += s
    return SearchPlan(_dedupe(tags) or ["text-generation"], _dedupe(terms)[:3], _params_hint(text))


def _str_list(v) -> List[str]:
    """A list of strings from the model, or [] for anything else (a bare string is not split)."""
    if not isinstance(v, list):
        return []
    return [x for x in v if isinstance(x, str)]


def _hint(v) -> Optional[int]:
    """A parameter-count hint only if it is a plausible finite number (10M..1T)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return int(v) if 1e7 <= v <= 1e12 else None


def _parse_llm(reply: str) -> Optional[dict]:
    try:
        d = json.loads(reply)
    except ValueError:
        m = re.search(r"\{.*\}", reply, re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except ValueError:
            return None
    return d if isinstance(d, dict) else None


def plan(
    text: str, client: Optional[Client] = None, llm_model: str = "mistral:7b-instruct", use_llm: bool = True
) -> SearchPlan:
    """Keyword plan, merged with a local model's suggestion when one is reachable.
    The model only adds search tags/terms; it never supplies facts about models."""
    base = keyword_plan(text)
    if not use_llm or client is None:
        return base
    if not client.available():
        base.note = "Ollama not running; used the keyword plan"
        return base
    try:
        reply = client.generate(
            llm_model,
            LLM_PROMPT % (", ".join(sorted(ALLOWED_TAGS)), text),
            options={"temperature": 0, "seed": 42},
            fmt="json",
            timeout=20,
        )["response"]
    except (OllamaError, KeyError, TypeError) as e:
        base.note = "local model failed (%s); used the keyword plan" % str(e)[:80]
        return base
    d = _parse_llm(reply)
    if d is None:
        base.note = "local model reply was not JSON; used the keyword plan"
        return base
    llm_tags = [t for t in _str_list(d.get("pipeline_tags")) if t in ALLOWED_TAGS]
    llm_terms = [t.strip().lower() for t in _str_list(d.get("search_terms")) if len(t.strip()) > 1]
    hint = _hint(d.get("max_params_hint"))
    if not llm_tags and not llm_terms:
        base.note = "local model gave no usable tags; used the keyword plan"
        return base
    return SearchPlan(
        pipeline_tags=_dedupe(base.pipeline_tags + llm_tags),
        search_terms=_dedupe(base.search_terms + llm_terms)[:3],
        max_params_hint=base.max_params_hint or hint,
        source="keyword+llm",
    )
