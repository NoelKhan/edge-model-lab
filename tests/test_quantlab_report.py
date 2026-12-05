from edge_model_lab import quantlab

GB = 1_000_000_000


def _run(quant, score, per_prompt, tok=50.0):
    return {
        "id": 1,
        "model": "hf.co/a/b:%s" % quant,
        "quant": quant,
        "score": score,
        "tok_s_median": tok,
        "ttft_ms_median": 120.0,
        "peak_ram_mb": 2000.0,
        "results": [{"prompt_id": p, "score": s} for p, s in per_prompt],
    }


RUNS = [
    _run("F16", 1.0, [("p1", 1.0), ("p2", 1.0)], tok=20),
    _run("Q8_0", 1.0, [("p1", 1.0), ("p2", 1.0)], tok=35),
    _run("Q3_K_M", 0.75, [("p1", 1.0), ("p2", 0.5)], tok=60),
]
SIZES = {"hf.co/a/b:F16": 4 * GB, "hf.co/a/b:Q8_0": 2 * GB, "hf.co/a/b:q3_k_m": 1 * GB}
META = {"repo": "a/b", "suite": "quant-quality", "device": "mac-m4-24gb", "sweep": "sw1"}


def test_build_rows_maths():
    rows = quantlab.build_rows(RUNS, SIZES)
    assert [r.label for r in rows] == ["F16", "Q8_0", "Q3_K_M"]
    assert [r.saved_pct for r in rows] == [0.0, 50.0, 75.0]
    assert [r.lost_pts for r in rows] == [0.0, 0.0, 25.0]
    assert rows[2].newly_failing == ["p2"] and rows[1].newly_failing == []
    assert rows[2].size_bytes == GB  # size lookup ignores case


def test_build_rows_averages_repeats_per_prompt():
    runs = [RUNS[0], _run("Q4_K_M", 0.75, [("p1", 1.0), ("p1", 0.5), ("p2", 1.0), ("p2", 1.0)])]
    assert quantlab.build_rows(runs, SIZES)[1].newly_failing == ["p1"]


def test_missing_size_gives_no_saving():
    rows = quantlab.build_rows(RUNS, {"hf.co/a/b:F16": 4 * GB})
    assert rows[1].size_bytes is None and rows[1].saved_pct is None
    assert rows[1].lost_pts == 0.0


def test_missing_baseline_gives_no_deltas():
    rows = quantlab.build_rows(RUNS[1:], SIZES, failed={"F16": "pull failed: nope"}, order=["F16", "Q8_0", "Q3_K_M"])
    assert [r.label for r in rows] == ["F16", "Q8_0", "Q3_K_M"]
    assert rows[0].error == "pull failed: nope" and rows[0].score is None
    assert rows[1].saved_pct is None and rows[1].lost_pts is None and rows[1].newly_failing == []
    assert "no baseline" in quantlab.verdict(rows).lower()


def test_failed_quant_row_appended_in_order():
    rows = quantlab.build_rows(RUNS[:1], SIZES, failed={"Q5_K_M": "boom"}, order=["F16", "Q5_K_M"])
    assert [(r.label, r.error) for r in rows] == [("F16", None), ("Q5_K_M", "boom")]


def test_explicit_baseline():
    rows = quantlab.build_rows(RUNS, SIZES, baseline="Q8_0")
    assert rows[0].saved_pct == -100.0 and rows[2].saved_pct == 50.0


def test_verdict_picks_smallest_within_five_points():
    rows = quantlab.build_rows(RUNS, SIZES)
    v = quantlab.verdict(rows)
    assert v.startswith("Q8_0 is the smallest quant within 5 points of F16")
    assert "50% less memory" in v


def test_verdict_none_within_threshold():
    runs = [RUNS[0], _run("Q2_K", 0.5, [("p1", 0.5), ("p2", 0.5)])]
    assert "only F16" in quantlab.verdict(quantlab.build_rows(runs, {"hf.co/a/b:F16": 4 * GB, "hf.co/a/b:Q2_K": GB}))


def test_markdown_report():
    md = quantlab.sweep_markdown(quantlab.build_rows(RUNS, SIZES), META)
    assert md.startswith("# Quantisation Lab: a/b")
    assert "| quant | size | memory saved |" in md
    assert "| Q3_K_M | 1.0 GB | 75% |" in md
    assert "p2" in md and "Q8_0 is the smallest quant" in md
    assert "█" in md  # text chart


def test_html_report_has_svg_and_escapes():
    rows = quantlab.build_rows(RUNS, SIZES, failed={"<b>": "x<y"}, order=["F16", "Q8_0", "Q3_K_M", "<b>"])
    page = quantlab.sweep_html(rows, dict(META, repo="a/<b>"))
    assert "<svg" in page and "</svg>" in page
    for label in ("F16", "Q8_0", "Q3_K_M"):
        assert label in page
    assert "a/&lt;b&gt;" in page and "x&lt;y" in page and "<b>" not in page


def test_build_rows_prefers_size_stored_on_the_run():
    runs = [dict(RUNS[0], size_bytes=4 * GB), dict(RUNS[1], size_bytes=GB)]
    rows = quantlab.build_rows(runs, {})
    assert rows[1].size_bytes == GB and rows[1].saved_pct == 75.0


def test_verdict_needs_sizes_when_none_known():
    rows = quantlab.build_rows(RUNS, {})
    assert "size" in quantlab.verdict(rows).lower() and "only F16" not in quantlab.verdict(rows)


def test_verdict_needs_sizes_when_baseline_size_missing():
    rows = quantlab.build_rows(RUNS, {"hf.co/a/b:Q8_0": 2 * GB, "hf.co/a/b:q3_k_m": GB})
    v = quantlab.verdict(rows)
    assert "0% less memory" not in v and "size" in v.lower()


def test_markdown_row_survives_multiline_error():
    md = quantlab.sweep_markdown(quantlab.build_rows(RUNS[:1], SIZES, failed={"Q8_0": "line one\nline two"}), META)
    row = [line for line in md.splitlines() if line.startswith("| Q8_0 |")]
    assert row and "line one line two" in row[0]


def test_svg_places_quants_bigger_than_the_baseline_left_of_zero():
    rows = quantlab.build_rows(RUNS, SIZES, baseline="Q8_0")  # F16 is -100% saved
    svg = quantlab._svg(rows)
    assert "-100%" in svg


def test_peak_ram_column_says_mib():
    md = quantlab.sweep_markdown(quantlab.build_rows(RUNS, SIZES), META)
    assert "2000 MiB" in md and "2000 MB" not in md
