"""Test doubles for the Ollama HTTP transport."""

from edge_model_lab.ollama import OllamaError


class FakeOllama:
    """Transport double. `routes` maps (method, path) to a value or a callable(body)."""

    def __init__(self, routes=None, down=False):
        self.routes = dict(routes or {})
        self.down = down
        self.calls = []

    def __call__(self, method, path, body, stream, timeout):
        self.calls.append((method, path, body, stream))
        if self.down:
            raise OllamaError("connection refused")
        r = self.routes.get((method, path))
        if r is None:
            raise OllamaError("404 %s %s" % (method, path))
        val = r(body) if callable(r) else r
        if isinstance(val, Exception):
            raise val
        return iter(val) if stream else val
