"""Tests for dashboard/generate_data.py (the dashboard data pipeline).

Fixture-free on purpose: these run under pytest and under a plain
import-and-call runner.  dashboard/ is not a package, so the module is
loaded by path.
"""
import contextlib
import importlib.util
import io
import json
import math
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "generate_data", ROOT / "dashboard" / "generate_data.py")
generate_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generate_data)


def _results(**tasks):
    base = {
        "memory_recall": {"mean": 1.0, "stdev": 0.0, "min": 1.0, "max": 1.0, "repeats": 5},
        "calibration": {"mean": 0.78, "stdev": 0.0, "min": 0.78, "max": 0.78, "repeats": 5},
        "bandit": {"mean": 0.13, "stdev": 0.01, "min": 0.12, "max": 0.14, "repeats": 5},
    }
    base.update(tasks)
    return {"repeats": 5, "tasks": base,
            "caveat": "Toy research tasks with small n; not evidence of AGI."}


def _fake_root(tmp, caveat="toy caveat", module_doc='"""A module."""'):
    root = Path(tmp)
    (root / "benchmarks").mkdir(parents=True)
    (root / "src" / "agi_core").mkdir(parents=True)
    (root / "tests").mkdir()
    results = _results()
    results["caveat"] = caveat
    results["generated_at_unix"] = 1798464255.0
    results["python"] = "3.12.3"
    (root / "benchmarks" / "results.json").write_text(json.dumps(results))
    (root / "src" / "agi_core" / "__init__.py").write_text('__version__ = "9.9.9"\n')
    (root / "src" / "agi_core" / "memory.py").write_text(module_doc + "\n")
    (root / "tests" / "test_sample.py").write_text(
        "def test_one():\n    pass\n\ndef test_two():\n    pass\n")
    return root


def _assert_raises(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_benchmark_rows_invert_bandit_and_keep_raw_stats():
    rows = generate_data.collect_benchmarks(_results())
    assert [r["name"] for r in rows] == ["memory_recall", "calibration", "bandit"]
    by_name = {r["name"]: r for r in rows}
    # bandit reports mean_regret (lower is better) -> chart value inverted,
    # raw mean preserved; calibration already reports 1-error.
    assert by_name["bandit"]["metric"] == "1 - mean_regret"
    assert math.isclose(by_name["bandit"]["value"], 0.87)
    assert by_name["bandit"]["rawMean"] == 0.13
    assert by_name["bandit"]["stdev"] == 0.01
    assert by_name["calibration"]["metric"] == "1 - error"
    assert by_name["calibration"]["value"] == 0.78
    assert by_name["memory_recall"]["metric"] == "accuracy"
    # n is repeats (runs aggregated); results.json has no per-run n.
    assert all(r["n"] == r["repeats"] == 5 for r in rows)


def test_benchmark_validation_rejects_bad_input():
    _assert_raises(lambda: generate_data.collect_benchmarks({}))
    _assert_raises(lambda: generate_data.collect_benchmarks({"tasks": {}}))
    _assert_raises(lambda: generate_data.collect_benchmarks(
        _results(bandit={"mean": 1.5, "repeats": 5})))          # maps below 0
    _assert_raises(lambda: generate_data.collect_benchmarks(
        _results(mystery={"mean": 2.0, "repeats": 5})))         # unknown, >1
    _assert_raises(lambda: generate_data.collect_benchmarks(
        _results(bandit={"mean": float("nan"), "repeats": 5})))
    _assert_raises(lambda: generate_data.collect_benchmarks(
        _results(bandit={"mean": 0.1, "repeats": 0})))
    _assert_raises(lambda: generate_data.collect_benchmarks(
        _results(bandit={"mean": True, "repeats": 5})))
    # An unknown task inside 0-1 passes through, honestly labelled.
    rows = generate_data.collect_benchmarks(
        _results(mystery={"mean": 0.5, "repeats": 3}))
    mystery = [r for r in rows if r["name"] == "mystery"][0]
    assert mystery["metric"] == "mean (as reported)" and mystery["value"] == 0.5
    assert mystery["n"] == 3


def test_collect_modules_docstring_fallback_and_unknown_area():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        (src / "__init__.py").write_text('"""pkg."""\n')
        (src / "memory.py").write_text(
            '"""Working memory. More detail here that should be dropped."""\n')
        (src / "planner.py").write_text("x = 1\n")  # no docstring -> fallback
        (src / "brand_new_thing.py").write_text('"""Shiny new module."""\n')
        modules = generate_data.collect_modules(src)
    by_name = {m["name"]: m for m in modules}
    assert "__init__" not in by_name
    assert by_name["memory"] == {"name": "memory", "area": "Memory",
                                 "blurb": "Working memory."}
    assert by_name["planner"]["blurb"] == generate_data.FALLBACK_BLURBS["planner"]
    assert by_name["brand_new_thing"]["area"] == "Other"  # never silently dropped


def test_count_tests_and_read_version():
    with tempfile.TemporaryDirectory() as tmp:
        tests = Path(tmp)
        (tests / "test_a.py").write_text(
            "def test_one():\n    pass\n\n"
            "async def test_two():\n    pass\n\n"
            "def helper():\n    def test_nested():\n        pass\n\n"
            "class TestThing:\n"
            "    def test_three(self):\n        pass\n"
            "    def not_a_test(self):\n        pass\n")
        (tests / "test_broken.py").write_text("def test_oops(:\n")
        (tests / "conftest.py").write_text("def test_ignored():\n    pass\n")
        assert generate_data.count_tests(tests) == (3, 2)
        assert generate_data.count_tests(tests / "missing") == (0, 0)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        (src / "__init__.py").write_text('__version__ = "1.2.3"\n')
        assert generate_data.read_version(src) == "1.2.3"
        (src / "__init__.py").write_text("x = 1\n")
        assert generate_data.read_version(src) == "unknown"


def test_render_escapes_script_breakout_and_round_trips():
    evil = '</script><script>alert("x")</script> & \u2028line\u2029sep \\ "q"'
    with tempfile.TemporaryDirectory() as tmp:
        root = _fake_root(tmp, caveat=evil,
                          module_doc='r"""Blurb ' + evil.replace('"', "'") + '"""')
        payload = generate_data.build_payload(root)
    for fmt in ("js", "json"):
        text = generate_data.render(payload, fmt)
        assert "</script>" not in text
        assert "<script>" not in text
        assert "\\u003c/script\\u003e" in text
        assert "\u2028" not in text and "\u2029" not in text
        body = text
        if fmt == "js":
            assert body.startswith("/*")  # static header, no interpolated data
            body = body.split("window.AGI_DASHBOARD_DATA = ", 1)[1].rstrip().rstrip(";")
        assert json.loads(body) == payload  # escapes are lossless


def test_build_payload_from_fake_root():
    with tempfile.TemporaryDirectory() as tmp:
        payload = generate_data.build_payload(_fake_root(tmp))
    assert payload["version"] == "9.9.9"
    assert payload["testCount"] == 2
    assert payload["stats"]["tests"] == 2 and payload["stats"]["testFiles"] == 1
    assert payload["stats"]["modules"] == len(payload["modules"]) == 1
    assert payload["benchmarkMeta"]["generatedAt"].endswith("Z")
    assert payload["benchmarkMeta"]["source"] == "benchmarks/results.json"
    assert "illustrative" in payload["generatedNote"]
    assert payload["memories"]  # playground still has samples
    # Shape app.js consumes is unchanged.
    assert all(set(m) >= {"name", "area", "blurb"} for m in payload["modules"])
    assert all(set(b) >= {"name", "metric", "value", "n"}
               for b in payload["benchmarks"])


def test_build_payload_missing_results_is_a_clear_error():
    with tempfile.TemporaryDirectory() as tmp:
        _assert_raises(lambda: generate_data.build_payload(Path(tmp)))


def test_cli_stdout_output_file_and_json_format():
    with tempfile.TemporaryDirectory() as tmp:
        root = _fake_root(tmp)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert generate_data.main(["--root", str(root), "--stdout"]) == 0
        assert "window.AGI_DASHBOARD_DATA = " in out.getvalue()
        assert not (root / "dashboard" / "data.js").exists()  # wrote nothing

        target = Path(tmp) / "nested" / "data.json"
        with contextlib.redirect_stdout(io.StringIO()):
            assert generate_data.main(
                ["--root", str(root), "--format", "json",
                 "--output", str(target)]) == 0
        assert json.loads(target.read_text())["version"] == "9.9.9"
        assert not list(target.parent.glob("*.tmp"))  # atomic write cleaned up

        with contextlib.redirect_stderr(io.StringIO()):
            assert generate_data.main(
                ["--root", str(Path(tmp) / "nope"), "--stdout"]) == 1


def test_real_repo_payload_matches_sources():
    payload = generate_data.build_payload(ROOT)
    src_modules = {p.stem for p in (ROOT / "src" / "agi_core").glob("*.py")} - {"__init__"}
    assert {m["name"] for m in payload["modules"]} == src_modules
    assert payload["stats"]["modules"] == len(src_modules)
    results = json.loads((ROOT / "benchmarks" / "results.json").read_text())
    assert [b["name"] for b in payload["benchmarks"]] == list(results["tasks"])
    for row in payload["benchmarks"]:
        assert 0.0 <= row["value"] <= 1.0
        assert row["rawMean"] == results["tasks"][row["name"]]["mean"]
    test_count, test_files = generate_data.count_tests(ROOT / "tests")
    assert payload["testCount"] == test_count >= 1
    assert payload["stats"]["testFiles"] == test_files
    assert payload["version"] == generate_data.read_version(ROOT / "src" / "agi_core")
    assert payload["version"] != "unknown"
