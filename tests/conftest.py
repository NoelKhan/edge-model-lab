import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(*parts):
    return json.loads((FIXTURES.joinpath(*parts)).read_text())


class FakeHubTransport:
    """Serves recorded HF responses. Detail URLs map to detail__<org>__<name>.json;
    search URLs map to search__<tag>__<filter>__<search>.json, or [] if absent."""

    def __init__(self):
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        u = urlparse(url)
        path = unquote(u.path)
        if path.startswith("/api/models/"):
            repo = path[len("/api/models/") :]
            f = FIXTURES / "hf" / ("detail__" + repo.replace("/", "__") + ".json")
        else:
            q = parse_qs(u.query)
            name = "search__%s__%s__%s.json" % (
                q.get("pipeline_tag", [""])[0],
                q.get("filter", [""])[0],
                q.get("search", [""])[0],
            )
            f = FIXTURES / "hf" / name
            if not f.exists():
                return []
        from edge_model_lab.hub import HubError

        if not f.exists():
            raise HubError("404 " + url)
        return json.loads(f.read_text())


@pytest.fixture
def hub_transport():
    return FakeHubTransport()


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("EML_DATA_DIR", str(tmp_path / "data"))
