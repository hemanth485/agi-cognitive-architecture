"""Tests for scripts/generate_module_catalogue.py and the docs it feeds.

Fixture-free on purpose (same style as test_dashboard_data.py): these
run under pytest and under a plain import-and-call runner. scripts/ is
not a package, so the generator is loaded by path.
"""
import importlib.util
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "generate_module_catalogue",
    ROOT / "scripts" / "generate_module_catalogue.py")
catalogue = importlib.util.module_from_spec(_spec)
# Register before exec: the generator uses @dataclass, which looks its
# module up in sys.modules while the class is being created.
sys.modules[_spec.name] = catalogue
_spec.loader.exec_module(catalogue)

SRC = ROOT / "src" / "agi_core"


def _write_pkg(tmp, files):
    """Create a fake package dir from {filename: source}; return its path."""
    pkg = Path(tmp) / "src" / "agi_core"
    pkg.mkdir(parents=True)
    for name, source in files.items():
        (pkg / name).write_text(source, encoding="utf-8")
    return pkg


def _by_stem(modules):
    return {m.stem: m for m in modules}


# --- real repository invariants -------------------------------------------

def test_every_source_module_is_catalogued_exactly_once():
    modules = catalogue.collect_modules(SRC, ROOT)
    on_disk = sorted(p.stem for p in SRC.glob("*.py"))
    assert sorted(m.stem for m in modules) == on_disk
    assert len({m.dotted for m in modules}) == len(modules)
    for m in modules:
        assert (ROOT / m.path).is_file(), m.path


def test_every_module_is_categorised_and_categories_are_not_stale():
    modules = catalogue.collect_modules(SRC, ROOT)
    assert [m.stem for m in modules
            if m.category == catalogue.UNCATEGORISED] == []
    listed = [stem for stems in catalogue.CATEGORIES.values() for stem in stems]
    assert len(listed) == len(set(listed)), "duplicate stem in CATEGORIES"
    assert set(listed) == {m.stem for m in modules}, (
        "CATEGORIES must list exactly the modules on disk; "
        "add new modules to the generator and drop removed ones")


def test_committed_catalogue_is_fresh_and_deterministic():
    rendered = catalogue.render_catalogue(catalogue.collect_modules(SRC, ROOT))
    assert rendered == catalogue.render_catalogue(
        catalogue.collect_modules(SRC, ROOT))
    committed = (ROOT / "docs" / "MODULES.md").read_text(encoding="utf-8")
    assert committed == rendered, (
        "docs/MODULES.md is stale; run "
        "python3 scripts/generate_module_catalogue.py")
    assert catalogue.main(["--check"]) == 0


def test_catalogue_rows_cover_each_module_with_api_and_deps():
    modules = catalogue.collect_modules(SRC, ROOT)
    rendered = catalogue.render_catalogue(modules)
    for m in modules:
        assert f"[`{m.dotted}`](../{m.path})" in rendered
        for name in m.public_api:
            assert f"`{name}`" in rendered
        for dep in m.internal_deps:
            assert dep in {other.stem for other in modules}
    assert f"**{len(modules)} modules" in rendered


def test_docs_index_links_every_doc_and_has_diagram():
    index = (ROOT / "docs" / "INDEX.md").read_text(encoding="utf-8")
    for doc in sorted((ROOT / "docs").glob("*.md")):
        if doc.name == "INDEX.md":
            continue
        assert f"]({doc.name})" in index, f"INDEX.md does not link {doc.name}"
    assert "```mermaid" in index and "flowchart" in index
    assert "generate_module_catalogue.py --check" in index


def test_relative_links_in_index_and_catalogue_resolve():
    for doc in ("INDEX.md", "MODULES.md"):
        text = (ROOT / "docs" / doc).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            path = (ROOT / "docs" / target.split("#", 1)[0]).resolve()
            assert path.exists(), f"{doc}: broken link {target}"


# --- extraction behaviour on synthetic sources -----------------------------

def test_summary_uses_first_paragraph_joined():
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _write_pkg(tmp, {"memory.py": (
            '"""First line\ncontinues here.\n\nSecond paragraph ignored."""\n'
            "class Store:\n    pass\n")})
        (module,) = catalogue.collect_modules(pkg, Path(tmp))
    assert module.summary == "First line continues here."
    assert module.documented is True
    assert module.category == "Memory & retrieval"
    assert module.public_api == ["Store"]


def test_summary_falls_back_to_documented_class_then_marker():
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _write_pkg(tmp, {
            "agent.py": 'class Agent:\n    """The loop."""\n',
            "planner.py": "class Planner:\n    pass\n",
        })
        modules = _by_stem(catalogue.collect_modules(pkg, Path(tmp)))
    assert modules["agent"].summary == (
        "The loop. (from `Agent`; no module docstring yet)")
    assert modules["agent"].documented is True
    assert modules["planner"].summary == "— (no module docstring yet)"
    assert modules["planner"].documented is False
    rendered = catalogue.render_catalogue(list(modules.values()))
    assert "undocumented so far: `planner`" in rendered


def test_public_api_excludes_private_and_uses_all_for_reexports():
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _write_pkg(tmp, {
            "__init__.py": '"""Pkg."""\nfrom .memory import Store\n'
                           '__all__ = ["Store"]\n',
            "memory.py": '"""Mem."""\nclass Store:\n    pass\n'
                         "class _Hidden:\n    pass\n"
                         "def helper():\n    pass\n"
                         "def _secret():\n    pass\n",
        })
        modules = _by_stem(catalogue.collect_modules(pkg, Path(tmp)))
    assert modules["__init__"].dotted == "agi_core"
    assert modules["__init__"].public_api == ["Store"]
    assert modules["memory"].public_api == ["Store", "helper"]


def test_internal_deps_relative_absolute_and_external():
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _write_pkg(tmp, {
            "memory.py": '"""Mem."""\n',
            "rag.py": '"""Rag."""\nimport os\nfrom .memory import Store\n'
                      "from agi_core import memory\n"
                      "import agi_core.memory\nfrom collections import Counter\n",
            "agent.py": '"""Agent."""\nfrom . import rag\n',
        })
        modules = _by_stem(catalogue.collect_modules(pkg, Path(tmp)))
    assert modules["rag"].internal_deps == ["memory"]
    assert modules["agent"].internal_deps == ["rag"]
    assert modules["memory"].internal_deps == []


def test_new_module_is_uncategorised_and_pipes_are_escaped():
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _write_pkg(tmp, {
            "brand_new.py": '"""A | B choice."""\nclass Thing:\n    pass\n'})
        modules = catalogue.collect_modules(pkg, Path(tmp))
    assert modules[0].category == catalogue.UNCATEGORISED
    rendered = catalogue.render_catalogue(modules)
    assert "## Other / uncategorised (1)" in rendered
    assert "A \\| B choice." in rendered


def test_main_writes_then_check_detects_staleness():
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _write_pkg(tmp, {"memory.py": '"""Mem."""\nclass Store:\n    pass\n'})
        output = Path(tmp) / "docs" / "MODULES.md"
        args = ["--src", str(pkg), "--output", str(output)]
        assert catalogue.main(args + ["--check"]) == 1  # missing = stale
        assert catalogue.main(args) == 0
        assert "`agi_core.memory`" in output.read_text(encoding="utf-8")
        assert catalogue.main(args + ["--check"]) == 0
        (pkg / "memory.py").write_text(
            '"""Changed."""\nclass Store:\n    pass\n', encoding="utf-8")
        assert catalogue.main(args + ["--check"]) == 1
