#!/usr/bin/env python3
"""Generate ``dashboard/data.js`` (or JSON) from real repository state.

Sources, all read-only and dependency-free (stdlib only):

* ``benchmarks/results.json`` -- written by ``benchmarks/run_benchmarks.py``
* ``src/agi_core/*.py``       -- module list; blurbs come from docstrings
* ``tests/test_*.py``         -- test-function count (parsed with ``ast``,
  never imported, so counting cannot execute test code)
* ``src/agi_core/__init__.py``-- ``__version__``

The output keeps the exact shape ``dashboard/app.js`` already consumes
(``window.AGI_DASHBOARD_DATA`` with ``version``, ``modules``, ``memories``
and ``benchmarks``) and adds ``testCount``, ``stats`` and
``benchmarkMeta`` for future panels.  The retrieval-playground
``memories`` stay illustrative samples -- there is no measured source
for them -- and are labelled as such in the payload.

Honesty notes
-------------
* ``results.json`` records only mean/stdev/min/max/repeats per task; it
  does not carry the metric name or the per-run sample size.  Metric
  labels therefore come from :data:`METRIC_LABELS` below (mirroring
  ``agi_core.evaluation`` / ``agi_core.benchmarks``) and ``n`` is the
  number of repeated runs aggregated, *not* an invented per-run ``n``.
* The chart needs 0-1, higher-is-better values.  ``bandit`` reports
  mean regret (lower is better), so it is published as
  ``1 - mean_regret`` with the raw mean kept in ``rawMean``.  A task
  whose mean falls outside 0-1 raises instead of being silently
  clamped: add an explicit mapping here first.
* No aggregate "AGI score" is computed, per project philosophy.

Safety: the payload is serialised with :func:`json.dumps` and then
``<``, ``>``, ``&``, U+2028 and U+2029 are unicode-escaped, so a string
containing e.g. ``</script>`` in a docstring or caveat cannot break
out if the file is ever inlined into HTML.  The escapes are valid in
both JSON and JavaScript and round-trip losslessly.  Writes are
atomic (temp file in the target directory + ``os.replace``).

Usage::

    python dashboard/generate_data.py              # rewrite dashboard/data.js
    python dashboard/generate_data.py --format json  # dashboard/data.json
    python dashboard/generate_data.py --stdout       # print, write nothing
    python benchmarks/run_benchmarks.py && python dashboard/generate_data.py
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Area grouping for the module grid.  Unknown future modules fall back
# to "Other" so they still appear instead of silently vanishing.
AREA_ORDER = [
    "Perception & attention",
    "Memory",
    "World & planning",
    "Learning",
    "Motivation",
    "Reasoning",
    "Language & LLM",
    "Social",
    "Integration",
    "Evaluation",
    "Other",
]

MODULE_AREAS = {
    "perception": "Perception & attention",
    "attention": "Perception & attention",
    "events": "Perception & attention",
    "activation": "Perception & attention",
    "memory": "Memory",
    "memory_stream": "Memory",
    "embeddings": "Memory",
    "vector_memory": "Memory",
    "rag": "Memory",
    "hybrid_retrieval": "Memory",
    "sqlite_memory": "Memory",
    "consolidation": "Memory",
    "persistence": "Memory",
    "concepts": "Memory",
    "cognitive_map": "Memory",
    "world_model": "World & planning",
    "planner": "World & planning",
    "htn": "World & planning",
    "search": "World & planning",
    "planning_search": "World & planning",
    "simulation": "World & planning",
    "predictive": "World & planning",
    "options": "World & planning",
    "learning": "Learning",
    "procedural": "Learning",
    "curriculum": "Learning",
    "continual_eval": "Learning",
    "episodic_control": "Learning",
    "generalization": "Learning",
    "abstraction": "Learning",
    "curiosity": "Motivation",
    "drives": "Motivation",
    "goal_management": "Motivation",
    "uncertainty": "Motivation",
    "learning_progress": "Motivation",
    "cost_critic": "Motivation",
    "reasoner": "Reasoning",
    "inference": "Reasoning",
    "theory_of_mind": "Reasoning",
    "metacognition": "Reasoning",
    "self_model": "Reasoning",
    "verification": "Reasoning",
    "language": "Language & LLM",
    "llm": "Language & LLM",
    "llm_backend": "Language & LLM",
    "tool_agent": "Language & LLM",
    "tools": "Language & LLM",
    "tool_firewall": "Language & LLM",
    "safety": "Language & LLM",
    "multi_agent": "Social",
    "reflection": "Social",
    "trajectory": "Social",
    "agent": "Integration",
    "blueprint_agent": "Integration",
    "integrated_agent": "Integration",
    "cognitive_cycle": "Integration",
    "configurator": "Integration",
    "compute_allocation": "Integration",
    "config": "Integration",
    "cli": "Integration",
    "server": "Integration",
    "tracing": "Integration",
    "evaluation": "Evaluation",
    "benchmarks": "Evaluation",
    "environments": "Evaluation",
    "retrieval_metrics": "Evaluation",
}

# Modules without a docstring keep the blurbs the hand-written
# dashboard/data.js used, so regenerating loses no information.
FALLBACK_BLURBS = {
    "agent": "The composed Agent tying modules together.",
    "memory": "Working, episodic and semantic memory.",
    "metacognition": "Confidence monitoring and self-assessment.",
    "planner": "Goal decomposition and plan selection.",
    "reasoner": "Rule-based inference over memory.",
    "safety": "Policy engine: allow / approve / deny.",
    "world_model": "Predictive model of environment dynamics.",
}

# task -> (published metric label, invert?) mirroring the EvalResult
# metric names in agi_core.evaluation / agi_core.benchmarks.
# "calibration" already reports 1-error there; "bandit" reports raw
# mean_regret and must be inverted for the higher-is-better chart.
METRIC_LABELS = {
    "memory_recall": ("accuracy", False),
    "gridworld_planning": ("solve_rate", False),
    "calibration": ("1 - error", False),
    "bandit": ("1 - mean_regret", True),
    "abstraction": ("solve_rate", False),
    "false_belief": ("accuracy", False),
    "safety_policy": ("accuracy", False),
}

# Illustrative samples for the retrieval playground only.  These are
# NOT measured data; the payload says so wherever they are described.
SAMPLE_MEMORIES = [
    {"text": "Ran 16 km around five lakes at sunrise, one week after the first half marathon.", "kind": "observation", "importance": 8, "source": "memory_stream"},
    {"text": "Completed 1 km freestyle swim with intervals every 25 metres; beginning of Ironman training.", "kind": "observation", "importance": 9, "source": "memory_stream"},
    {"text": "Interval training improves VO2 max; short fast repeats raise sustainable pace.", "kind": "fact", "importance": 6, "source": "training"},
    {"text": "Zone 2 easy runs build the aerobic base underneath speed work.", "kind": "fact", "importance": 5, "source": "training"},
    {"text": "The planner searches over goals and actions using the world model.", "kind": "fact", "importance": 6, "source": "architecture"},
    {"text": "Safety layer denied the delete_all action; policy requires approval.", "kind": "observation", "importance": 7, "source": "safety"},
    {"text": "Reflection: recurring themes are running, swimming, and consistency.", "kind": "reflection", "importance": 7, "source": "memory_stream"},
    {"text": "Carbohydrate loading before a marathon tops up glycogen stores.", "kind": "fact", "importance": 4, "source": "nutrition"},
    {"text": "Gridworld Dyna agent improved from 87 steps to 8 steps after learning.", "kind": "observation", "importance": 6, "source": "evaluation"},
    {"text": "Freestyle efficiency: long body line, early vertical forearm catch, steady exhalation.", "kind": "fact", "importance": 6, "source": "swimming"},
]

JS_HEADER = """\
/*
 * GENERATED by dashboard/generate_data.py -- do not edit by hand.
 * Sources: benchmarks/results.json, src/agi_core/*.py, tests/test_*.py.
 * Regenerate: python dashboard/generate_data.py
 * Benchmarks are real output of benchmarks/run_benchmarks.py (toy
 * tasks, small n; not evidence of AGI).  Memories are illustrative
 * samples for the retrieval playground, not measured data.
 */
"""


def _blurb(path: Path) -> str:
    """First docstring sentence/line, whitespace-collapsed, truncated."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return FALLBACK_BLURBS.get(path.stem, "")
    doc = ast.get_docstring(tree)
    if not doc:
        return FALLBACK_BLURBS.get(path.stem, "")
    text = " ".join(doc.split())
    # Prefer the first sentence when it is reasonably short.
    head, sep, _ = text.partition(". ")
    if sep and 10 <= len(head) <= 140:
        text = head + "."
    if len(text) > 140:
        text = text[:137].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return text


def collect_modules(src_dir: Path) -> list[dict]:
    """Module list mirroring ``src_dir/*.py`` (package ``__init__`` excluded)."""
    modules = [
        {
            "name": path.stem,
            "area": MODULE_AREAS.get(path.stem, "Other"),
            "blurb": _blurb(path),
        }
        for path in sorted(src_dir.glob("*.py"))
        if path.stem != "__init__"
    ]
    modules.sort(key=lambda m: (AREA_ORDER.index(m["area"]), m["name"]))
    return modules


def _is_test_function(node: ast.AST) -> bool:
    return (
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    )


def count_tests(tests_dir: Path) -> tuple[int, int]:
    """(test functions, test files), counted via ``ast`` -- no imports run.

    Counts module-level ``test_*`` functions and ``test_*`` methods of
    ``Test*`` classes.  Parametrised cases are counted once (the repo
    currently uses no parametrisation).
    """
    total = 0
    files = sorted(tests_dir.glob("test_*.py")) if tests_dir.is_dir() else []
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if _is_test_function(node):
                total += 1
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                total += sum(1 for child in node.body if _is_test_function(child))
    return total, len(files)


def read_version(src_dir: Path) -> str:
    """``__version__`` literal from the package ``__init__``, else "unknown"."""
    init = src_dir / "__init__.py"
    try:
        tree = ast.parse(init.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return "unknown"
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets
        ):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return node.value.value
    return "unknown"


def _finite_number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def collect_benchmarks(results: dict) -> list[dict]:
    """Dashboard benchmark rows from a parsed ``benchmarks/results.json``.

    Input order is preserved.  Each row keeps ``rawMean``/``stdev``/
    ``min``/``max``/``repeats`` alongside the chart-ready ``value``;
    ``n`` equals ``repeats`` (runs aggregated), because results.json
    does not record per-run sample sizes.
    """
    if not isinstance(results, dict) or not isinstance(results.get("tasks"), dict):
        raise ValueError("benchmark results must be an object with a 'tasks' object")
    if not results["tasks"]:
        raise ValueError("benchmark results contain no tasks")
    rows = []
    for name, stats in results["tasks"].items():
        if not isinstance(stats, dict):
            raise ValueError(f"task {name!r}: stats must be an object")
        mean = _finite_number(stats.get("mean"), f"task {name!r} mean")
        repeats = stats.get("repeats", results.get("repeats"))
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f"task {name!r}: repeats must be a positive integer")
        metric, invert = METRIC_LABELS.get(name, ("mean (as reported)", False))
        value = 1.0 - mean if invert else mean
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"task {name!r}: mean {mean} does not map into 0-1 for the "
                "dashboard chart; add an explicit METRIC_LABELS mapping in "
                "dashboard/generate_data.py instead of clamping it"
            )
        row = {
            "name": str(name),
            "metric": metric,
            "value": value,
            "n": repeats,
            "rawMean": mean,
            "repeats": repeats,
        }
        for key in ("stdev", "min", "max"):
            if key in stats:
                row[key] = _finite_number(stats[key], f"task {name!r} {key}")
        rows.append(row)
    return rows


def build_payload(root: Path = REPO_ROOT, results_path: Path | None = None) -> dict:
    """Assemble the full dashboard payload from the repository at ``root``."""
    root = Path(root)
    results_path = Path(results_path) if results_path else root / "benchmarks" / "results.json"
    try:
        results = json.loads(results_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(
            f"cannot read {results_path} ({exc}); run "
            "benchmarks/run_benchmarks.py first"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{results_path} is not valid JSON: {exc}") from exc

    src_dir = root / "src" / "agi_core"
    modules = collect_modules(src_dir)
    benchmarks = collect_benchmarks(results)
    test_count, test_files = count_tests(root / "tests")
    caveat = str(results.get("caveat") or
                 "Toy research tasks with small n; not evidence of AGI.")

    generated_at = None
    stamp = results.get("generated_at_unix")
    if isinstance(stamp, (int, float)) and not isinstance(stamp, bool) \
            and math.isfinite(float(stamp)):
        generated_at = datetime.fromtimestamp(
            float(stamp), tz=timezone.utc).isoformat().replace("+00:00", "Z")

    return {
        "generatedNote": (
            "Generated by dashboard/generate_data.py from "
            "benchmarks/results.json + src/agi_core module list + "
            f"tests/ ({test_count} test functions). {caveat} "
            "Memories are illustrative samples, not measured data."
        ),
        "version": read_version(src_dir),
        "testCount": test_count,
        "stats": {
            "modules": len(modules),
            "areas": len({m["area"] for m in modules}),
            "tests": test_count,
            "testFiles": test_files,
            "benchmarks": len(benchmarks),
            "memories": len(SAMPLE_MEMORIES),
        },
        "benchmarkMeta": {
            "source": "benchmarks/results.json",
            "generatedAt": generated_at,
            "python": results.get("python"),
            "platform": results.get("platform"),
            "repeats": results.get("repeats"),
            "caveat": caveat,
        },
        "modules": modules,
        "memories": [dict(m) for m in SAMPLE_MEMORIES],
        "benchmarks": benchmarks,
    }


def safe_json(payload: dict) -> str:
    """JSON text that is also safe to inline in an HTML ``<script>`` block."""
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    return (
        text.replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
    )


def render(payload: dict, fmt: str = "js") -> str:
    if fmt == "json":
        return safe_json(payload) + "\n"
    if fmt == "js":
        return JS_HEADER + "window.AGI_DASHBOARD_DATA = " + safe_json(payload) + ";\n"
    raise ValueError(f"unknown format {fmt!r} (expected 'js' or 'json')")


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="repository root (default: parent of dashboard/)")
    parser.add_argument("--results", type=Path, default=None,
                        help="benchmark results JSON (default: <root>/benchmarks/results.json)")
    parser.add_argument("--format", choices=("js", "json"), default="js",
                        help="js: window.AGI_DASHBOARD_DATA assignment; json: bare payload")
    parser.add_argument("--output", type=Path, default=None,
                        help="output path, or '-' for stdout "
                             "(default: <root>/dashboard/data.js or data.json)")
    parser.add_argument("--stdout", action="store_true",
                        help="print to stdout and write nothing")
    args = parser.parse_args(argv)

    try:
        payload = build_payload(args.root, args.results)
    except ValueError as exc:
        print(f"generate_data: {exc}", file=sys.stderr)
        return 1
    text = render(payload, args.format)

    if args.stdout or (args.output is not None and str(args.output) == "-"):
        sys.stdout.write(text)
        return 0
    output = args.output or (
        args.root / "dashboard" / ("data.js" if args.format == "js" else "data.json"))
    write_atomic(output, text)
    stats = payload["stats"]
    print(
        f"wrote {output} ({stats['modules']} modules, "
        f"{stats['benchmarks']} benchmarks, {stats['tests']} tests, "
        f"v{payload['version']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
