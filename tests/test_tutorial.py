"""Tests for examples/tutorial.py (the notebook-style walkthrough).

Fixture-free on purpose, like tests/test_dashboard_data.py: these run
under pytest and under a plain import-and-call runner.  ``examples/``
is not a package, so the module is loaded by path.  The tutorial must
stay offline and write nothing: chapters return plain dicts, and the
benchmark/dashboard chapters only read.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "tutorial", ROOT / "examples" / "tutorial.py")
tutorial = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tutorial)

EXPECTED_CHAPTERS = ["agent", "rag", "tools", "benchmarks",
                     "dashboard", "integrated"]


def test_chapter_registry_and_order():
    assert list(tutorial.CHAPTERS) == EXPECTED_CHAPTERS
    assert set(tutorial.TITLES) == set(EXPECTED_CHAPTERS)


def test_run_tutorial_rejects_unknown_chapter():
    try:
        tutorial.run_tutorial(["nope"])
    except ValueError as exc:
        assert "nope" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_chapter_agent_trace_is_safety_checked():
    out = tutorial.chapter_agent()
    assert out["goal"] == "help user learn"
    assert out["plan"][:2] == ["understand goal", "make plan"]
    # The destructive candidate is never the chosen action here.
    assert out["action"] in ("ask_clarifying_question", "make_plan")
    assert out["allowed"] is True
    assert out["workspace"] == ["user asked for a study plan"]
    assert any("plan delivered" in s
               for s in out["inferred_after_learning"])


def test_chapter_rag_grounded_cited_and_abstains():
    out = tutorial.chapter_rag()
    assert out["memory_stats"]["documents"] == len(tutorial.DOCS)
    assert out["search_hits"][0]["source"] == "swimming"
    assert out["grounded"] is True
    assert "VO2 max" in out["grounded_answer"]
    assert "[1]" in out["grounded_answer"]
    assert out["citations"][0]["source"] == "training"
    # Nothing relevant in memory -> abstention, not invention.
    assert out["abstention"]["grounded"] is False
    assert "don't have enough" in out["abstention"]["answer"]


def test_chapter_tools_firewall_denies_without_side_effects():
    out = tutorial.chapter_tools()
    assert out["calculator_result"] == 42
    assert out["registry_audit_entries"] >= 1
    attempts = out["firewall_attempts"]
    by_tool = {}
    for attempt in attempts:
        by_tool.setdefault(attempt["tool"], []).append(attempt)
    # Unknown tool, destructive-over-ceiling, unapproved external,
    # truthy-string "approval", and unexpected arg keys all denied.
    assert by_tool["shell"][0]["allowed"] is False
    assert by_tool["delete_record"][0]["allowed"] is False
    publish = by_tool["publish_report"]
    assert [p["allowed"] for p in publish] == [False, False, True]
    assert publish[0]["requires_approval"] is True
    calc = by_tool["calculator"]
    assert [c["allowed"] for c in calc] == [True, False]
    # The whole point: no side effect until real approval.
    assert out["side_effects_before_approval"] == []
    assert out["side_effects_after_approval"] == [
        ["published", "weekly report"]]


def test_chapter_benchmarks_narrow_rows_no_aggregate():
    out = tutorial.chapter_benchmarks()
    assert out["aggregate_agi_score"] is None
    assert "not evidence of AGI" in out["caveat"]
    tasks = {row["task"] for row in out["rows"]}
    assert {"memory_recall", "gridworld_planning", "calibration",
            "bandit", "safety_policy"} <= tasks
    for row in out["rows"]:
        assert row["metric"] and row["n"] > 0
        assert 0.0 <= row["score"] <= 1.0
    # bandit is the lower-is-better row; the metric name must say so.
    bandit = next(r for r in out["rows"] if r["task"] == "bandit")
    assert bandit["metric"] == "mean_regret"


def test_chapter_dashboard_files_exist_and_no_writes():
    data_js = ROOT / "dashboard" / "data.js"
    before = data_js.read_bytes() if data_js.exists() else None
    out = tutorial.chapter_dashboard()
    assert all(out["files_present"].values()), out["files_present"]
    assert "http.server" in out["serve"]
    assert any("generate_data.py" in cmd for cmd in out["refresh_data"])
    after = data_js.read_bytes() if data_js.exists() else None
    assert before == after  # read-only chapter


def test_chapter_integrated_capstone():
    out = tutorial.chapter_integrated()
    assert out["finish_reason"] == "final"
    assert "42" in out["answer"] and "[training]" in out["answer"]
    assert [s.split("[")[0] for s in out["stages"]] == [
        "perceive", "retrieve", "plan", "tool_and_firewall", "learn"]
    assert out["rag_grounded"] is True
    assert out["tool_executions"] == [
        {"name": "calculator", "ok": True, "result": 42}]
    assert out["audit_chain_valid"] is True
    assert "don't have enough" in out["abstention_answer"]


def test_full_tutorial_is_json_serialisable():
    results = tutorial.run_tutorial()
    assert list(results) == EXPECTED_CHAPTERS
    json.dumps(results)  # must not raise


def test_main_json_and_single_chapter(capsys=None):
    # capsys is accepted for pytest; fall back to redirect_stdout so
    # the test also runs under a plain import-and-call runner.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert tutorial.main(["--json"]) == 0
    payload = json.loads(buf.getvalue())
    assert list(payload) == EXPECTED_CHAPTERS

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert tutorial.main(["--chapter", "rag"]) == 0
    text = buf.getvalue()
    assert "2. Vector memory" in text
    assert "1. The minimal agent" not in text


def test_tutorial_doc_covers_every_chapter():
    doc = (ROOT / "docs" / "TUTORIAL.md").read_text(encoding="utf-8")
    for name in EXPECTED_CHAPTERS:
        assert f"--chapter {name}" in doc, name
    for phrase in ("pip install -e .", "honest", "not achieved AGI",
                   "dashboard/index.html", "run_benchmarks.py"):
        assert phrase.lower() in doc.lower(), phrase
