"""Prompt suites (JSON) and the checks that score a model's answers."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

CHECKS = ("contains_any", "contains_all", "not_contains", "regex", "max_words", "json_valid")


class SuiteError(ValueError):
    pass


@dataclass
class Prompt:
    id: str
    prompt: str
    system: Optional[str]
    checks: List[dict]


@dataclass
class Suite:
    name: str
    description: str
    prompts: List[Prompt]
    hash: str


def _check_arg_problem(kind: str, arg) -> Optional[str]:
    if kind in ("contains_any", "contains_all", "not_contains"):
        if not isinstance(arg, list) or not arg or not all(isinstance(x, str) for x in arg):
            return "needs a non-empty list of strings"
    elif kind == "regex":
        if not isinstance(arg, str):
            return "needs a string"
        try:
            re.compile(arg)
        except re.error as e:
            return "bad regex (%s)" % e
    elif kind == "max_words":
        if isinstance(arg, bool) or not isinstance(arg, int) or arg < 1:
            return "needs a positive whole number"
    elif kind == "json_valid" and not isinstance(arg, bool):
        return "needs true or false"
    return None


def load(path) -> Suite:
    path = Path(path)
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise SuiteError("can't read suite %s: %s" % (path, e)) from e
    if not isinstance(d, dict) or not d.get("name") or not isinstance(d.get("prompts"), list) or not d["prompts"]:
        raise SuiteError("%s: a suite needs a name and a non-empty prompts list" % path)
    prompts, seen = [], set()
    for i, p in enumerate(d["prompts"]):
        if not isinstance(p, dict) or not p.get("id") or not p.get("prompt"):
            raise SuiteError("%s: prompt #%d needs id and prompt" % (path, i + 1))
        if p["id"] in seen:
            raise SuiteError("%s: duplicate prompt id %r" % (path, p["id"]))
        seen.add(p["id"])
        checks = p.get("checks") or []
        for c in checks:
            if not isinstance(c, dict) or len(c) != 1 or next(iter(c)) not in CHECKS:
                raise SuiteError(
                    "%s: prompt %r has a bad check %r (one of %s per item)" % (path, p["id"], c, ", ".join(CHECKS))
                )
            problem = _check_arg_problem(*next(iter(c.items())))
            if problem:
                raise SuiteError("%s: prompt %r check %r: %s" % (path, p["id"], c, problem))
        prompts.append(Prompt(p["id"], p["prompt"], p.get("system"), checks))
    canon = json.dumps(d, sort_keys=True, separators=(",", ":"))
    return Suite(d["name"], d.get("description", ""), prompts, hashlib.sha256(canon.encode()).hexdigest()[:12])


def _json_ok(text: str) -> bool:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    if m:
        t = m.group(1)
    try:
        json.loads(t)
        return True
    except ValueError:
        return False


def _check(text: str, kind: str, arg) -> bool:
    low = text.lower()
    if kind == "contains_any":
        return any(s.lower() in low for s in arg)
    if kind == "contains_all":
        return all(s.lower() in low for s in arg)
    if kind == "not_contains":
        return not any(s.lower() in low for s in arg)
    if kind == "regex":
        return re.search(arg, text, re.I | re.M) is not None
    if kind == "max_words":
        return len(text.split()) <= int(arg)
    if kind == "json_valid":
        return _json_ok(text) == bool(arg)
    raise SuiteError("unknown check %s" % kind)


def score_response(text: str, checks: List[dict]) -> Tuple[float, List[str]]:
    """Fraction of checks passed, and the names of the failed ones."""
    if not checks:
        return 1.0, []
    failed = [k for c in checks for k, v in c.items() if not _check(text, k, v)]
    return (len(checks) - len(failed)) / len(checks), failed
