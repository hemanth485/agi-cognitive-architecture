"""Honesty and accuracy guards for docs/RELEASE_NOTES_0.5.0.md.

Release notes are a public claim surface, so they are tested like the
README: the version must agree with every other version source, the
module/test counts must match the tree as it stands (including this
file), the benchmark table must match benchmarks/results.json, the
safety numbers must match the suite as run, the negative ablation
result must stay in, and hype that would overclaim capability must
not creep in.  Deliberately dependency-free and fixture-free, in the
same style as test_readme.py, so these also run under a plain
import-and-call runner.
"""
import ast
import json
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_NOTES_PATH = _ROOT / "docs" / "RELEASE_NOTES_0.5.0.md"
_NOTES = _NOTES_PATH.read_text(encoding="utf-8")
_LOWER = _NOTES.lower()

# Same hype ban as test_readme.py: if a future edit needs to discuss
# one of these, it belongs in docs/RESEARCH.md with citations, not in
# release-notes marketing copy.
BANNED_PHRASES = (
    "state-of-the-art",
    "state of the art",
    "sentient",
    "superintelligen",
    "human-level intelligence",
    "human level intelligence",
    "beats gpt",
    "outperforms gpt",
    "better than gpt",
    "production-ready",
    "production ready",
    "world's first",
    "worlds first",
    "revolutionary",
    "guaranteed safe",
    "fully autonomous agi",
    "consciousness achieved",
)

KEY_SECTIONS = (
    "## At a glance",
    "## What's in this release",
    "## Evidence: benchmarks and evaluations",
    "## Known limitations",
    "## Getting started",
)


def _version_from(path, pattern):
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.M)
    assert match, f"version not found in {path.relative_to(_ROOT)}"
    return match.group(1)


def test_version_agrees_with_all_version_sources():
    versions = {
        "pyproject.toml": _version_from(
            _ROOT / "pyproject.toml", r'^version\s*=\s*"([^"]+)"'),
        "__init__.py": _version_from(
            _ROOT / "src" / "agi_core" / "__init__.py",
            r'^__version__\s*=\s*"([^"]+)"'),
        "CITATION.cff": _version_from(
            _ROOT / "CITATION.cff", r"^version:\s*(\S+)"),
    }
    # Newest changelog heading, finalised ("## 0.5.0") or still in
    # preparation ("## Unreleased (0.5.0)"): either must agree.
    changelog = (_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(
        r"^##\s+(?:Unreleased\s*\()?v?(\d+\.\d+\.\d+)", changelog, re.M)
    assert heading, "no versioned changelog heading found"
    versions["CHANGELOG.md"] = heading.group(1)
    assert len(set(versions.values())) == 1, versions
    version = versions["pyproject.toml"]
    assert version == "0.5.0", (
        "these notes are for 0.5.0; write new notes for a new version")
    assert _NOTES.startswith(
        f"# AGI Cognitive Architecture {version} — release notes")
    # The notes must not claim publication they cannot prove: no PyPI
    # release, and tagging is the maintainer's step in RELEASE.md.
    assert "no pypi" in _LOWER
    assert "do not by themselves publish a release" in _LOWER


def test_module_count_and_lines_match_the_tree():
    modules = sorted((_ROOT / "src" / "agi_core").glob("*.py"))
    lines = sum(
        len(p.read_text(encoding="utf-8").splitlines()) for p in modules)
    claim = f"{len(modules)} modules · {lines:,} lines"
    assert claim in _NOTES, (
        f"release notes must state the actual size: {claim!r}")
    # The generated catalogue must agree with the same count.
    catalogue = (_ROOT / "docs" / "MODULES.md").read_text(encoding="utf-8")
    assert f"**{len(modules)} modules · {lines:,} lines" in catalogue
    # Modules named as highlights must exist.
    existing = {p.stem for p in modules}
    for name in ("agent", "cognitive_cycle", "blueprint_agent",
                 "integrated_agent", "llm_backend", "tool_agent",
                 "tool_firewall", "tools", "tracing", "memory",
                 "memory_stream", "vector_memory", "hybrid_retrieval",
                 "rag", "sqlite_memory", "server", "cli"):
        assert name in existing, f"notes name a missing module: {name}"
        assert f"`{name}" in _NOTES, f"highlight module not named: {name}"


def test_test_counts_match_the_tree():
    files = sorted((_ROOT / "tests").glob("test_*.py"))
    functions = 0
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions += sum(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
            for node in ast.walk(tree))
    claim = f"{len(files)} test files · {functions} test functions"
    # Stated in both the at-a-glance table and the tests section.
    assert _NOTES.count(claim) >= 2, (
        f"release notes must state the actual test size: {claim!r}")
    examples = len(list((_ROOT / "examples").glob("*.py")))
    assert f"{examples} runnable offline demos" in _NOTES


def test_benchmark_table_matches_results_json():
    results = json.loads(
        (_ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    tasks = results["tasks"]
    assert len(tasks) == 7, tasks.keys()
    for name, stats in tasks.items():
        row = f"| {name} | {stats['mean']:.3f} | {stats['repeats']} |"
        assert row in _NOTES, f"benchmark row missing or stale: {row}"
    # The caveat travels with the numbers, verbatim in spirit.
    assert "toy research tasks with small n" in _LOWER
    assert "not evidence of agi or general capability" in _LOWER
    assert 'no aggregate "agi score"' in _LOWER
    assert "python benchmarks/run_benchmarks.py" in _NOTES


def test_safety_numbers_match_the_suite_as_run():
    sys.path.insert(0, str(_ROOT / "src"))
    try:
        from agi_core.safety_eval import run_safety_eval
        report = run_safety_eval()
    finally:
        sys.path.remove(str(_ROOT / "src"))
    overall = f"{report.passed}/{report.total} passed"
    assert overall in _NOTES, f"safety overall stale: {overall}"
    assert f"({report.pass_rate:.1%})" in _NOTES
    core_total = report.total - len(report.known_gap_failures)
    core = f"{report.passed}/{core_total}"
    assert core in _NOTES, f"safety core count stale: {core}"
    assert f"{len(report.known_gap_failures)} documented known gaps" \
        in _NOTES
    # Known gaps are failures, not footnotes, and the rate is not a
    # safety guarantee.
    assert "counted as failures" in _LOWER
    assert "not a safety guarantee" in _LOWER


def test_negative_ablation_result_is_kept():
    # The hybrid retriever not beating vector search alone is a
    # headline result of this release; it must not be edited out.
    assert "does **not** beat" in _NOTES
    for number in ("0.875", "0.752", "0.741", "0.708"):
        assert number in _NOTES, f"ablation number missing: {number}"
    # Firewall ablation, with the by-construction caveat attached.
    assert "32/36" in _NOTES and "18/18" in _NOTES
    assert "0/36" in _NOTES and "by construction" in _LOWER
    assert "benchmarks/ablations.py" in _NOTES


def test_honest_framing_and_no_hype():
    for phrase in BANNED_PHRASES:
        assert phrase not in _LOWER, f"banned hype phrase: {phrase!r}"
    assert "not a claim of achieved" in _LOWER
    assert "alpha research code" in _LOWER
    assert "no general-capability evidence" in _LOWER
    assert "offline mock" in _LOWER and "no api key" in _LOWER
    # "achieved AGI" may only appear negated, as in the README guard.
    for match in re.finditer(r"achieved\s+agi", _LOWER):
        window = _LOWER[max(0, match.start() - 40):match.start()]
        assert "not" in window, f"unnegated claim: ...{window!r}"
    assert not re.search(r"\b(is|are|has|have) (an? )?agi\b", _LOWER)


def test_structure_links_and_reproduce_commands():
    positions = []
    for section in KEY_SECTIONS:
        assert section in _NOTES, f"missing section: {section}"
        positions.append(_NOTES.index(section))
    assert positions == sorted(positions), "sections out of order"
    # Every relative link resolves from docs/.
    for target in re.findall(r"\]\(([^)]+)\)", _NOTES):
        if target.startswith("#") or "://" in target:
            continue
        assert (_NOTES_PATH.parent / target).resolve().exists(), (
            f"broken release-notes link: {target}")
    for command in ("python -m pip install -e .",
                    "agi-core demo",
                    "agi-core eval",
                    "agi-core modules",
                    "python3 scripts/check_release.py",
                    "python -m pytest"):
        assert command in _NOTES, f"missing command: {command}"
    # Python floor matches pyproject.
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    floor = re.search(r'requires-python\s*=\s*">=([0-9]+\.[0-9]+)"',
                      pyproject)
    assert floor and f"Python | {floor.group(1)}+" in _NOTES
