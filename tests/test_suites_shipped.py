from edge_model_lab import suites
from edge_model_lab.paths import PROJECT_ROOT


def test_every_shipped_suite_loads():
    paths = sorted((PROJECT_ROOT / "suites").glob("*.json"))
    assert paths
    for p in paths:
        suites.load(p)


def test_quant_quality_suite_is_big_enough():
    s = suites.load(PROJECT_ROOT / "suites" / "quant-quality.json")
    assert len(s.prompts) >= 20
    assert sum(len(p.checks) for p in s.prompts) >= 45
    assert all(p.checks for p in s.prompts)
