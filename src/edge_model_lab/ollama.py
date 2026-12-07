"""Minimal Ollama HTTP client (standard library only)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

DEFAULT_URL = "http://127.0.0.1:11434"
Transport = Callable[[str, str, Optional[dict], bool, float], Any]


class OllamaError(Exception):
    pass


def iter_ndjson(fp: Iterable[bytes]) -> Iterator[dict]:
    for line in fp:
        line = line.strip()
        if line:
            yield json.loads(line)


def _urllib_transport(base_url: str) -> Transport:
    def transport(method, path, body, stream, timeout):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            base_url + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)  # nosec B310 - Client checks the scheme
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:200]
            raise OllamaError("Ollama returned %s for %s: %s" % (e.code, path, detail)) from e
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError("Ollama unreachable at %s: %s" % (base_url, e)) from e
        if stream:

            def gen():
                with resp:
                    try:
                        yield from iter_ndjson(resp)
                    except OSError as e:
                        raise OllamaError("stream broke: %s" % e) from e

            return gen()
        with resp:
            return json.load(resp)

    return transport


class Client:
    def __init__(self, base_url: str = DEFAULT_URL, transport: Optional[Transport] = None):
        if not base_url.startswith(("http://", "https://")):
            raise OllamaError("Ollama URL must be http(s), got %r" % base_url)
        self.base_url = base_url.rstrip("/")
        self.transport = transport or _urllib_transport(self.base_url)

    def _call(self, method: str, path: str, body: Optional[dict] = None, stream: bool = False, timeout: float = 10):
        return self.transport(method, path, body, stream, timeout)

    def available(self) -> bool:
        try:
            self.version()
            return True
        except OllamaError:
            return False

    def version(self) -> str:
        return self._call("GET", "/api/version", timeout=3)["version"]

    def models(self) -> List[dict]:
        return list(self._call("GET", "/api/tags").get("models", []))

    def tags(self) -> List[str]:
        return [m["name"] for m in self.models()]

    def ps(self) -> List[dict]:
        return list(self._call("GET", "/api/ps", timeout=3).get("models", []))

    def pull(self, model: str) -> Iterator[dict]:
        return self._call("POST", "/api/pull", {"model": model, "stream": True}, stream=True, timeout=3600)

    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
        stream: bool = False,
        timeout: float = 120,
        fmt: Optional[str] = None,
    ):
        body: Dict[str, Any] = {"model": model, "prompt": prompt, "stream": stream}
        if system:
            body["system"] = system
        if options:
            body["options"] = options
        if fmt:
            body["format"] = fmt
        return self._call("POST", "/api/generate", body, stream=stream, timeout=timeout)
