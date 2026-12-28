#!/usr/bin/env python3
"""Generate ``docs/MODULES.md`` from the source tree (stdlib only, offline).

The catalogue is derived by parsing every ``.py`` file under
``src/agi_core/`` with :mod:`ast` -- modules are never imported, so
generation has no side effects and needs no installed dependencies.
For each module it records the summary (first paragraph of the module
docstring, falling back to the first documented public class/function),
the public API (top-level public classes and functions, or ``__all__``
for re-export modules such as ``__init__``), internal dependencies
(imports of sibling ``agi_core`` modules), and line count.

Usage::

    python3 scripts/generate_module_catalogue.py           # rewrite docs/MODULES.md
    python3 scripts/generate_module_catalogue.py --check   # exit 1 if it is stale

New modules land in "Other / uncategorised" until they are added to
``CATEGORIES`` below; ``tests/test_module_catalogue.py`` fails while any
module is uncategorised, so the catalogue cannot silently drift.
"""
from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "src" / "agi_core"
DEFAULT_OUTPUT = ROOT / "docs" / "MODULES.md"
PACKAGE = "agi_core"
UNCATEGORISED = "Other / uncategorised"

# Category -> module stems, in display order. Every module under
# src/agi_core/ must appear exactly once (enforced by the tests).
CATEGORIES: dict[str, tuple[str, ...]] = {
    "Integration & entry points": (
        "__init__", "agent", "blueprint_agent", "cognitive_cycle",
        "integrated_agent", "cli", "config", "server",
    ),
    "Perception, attention & workspace": (
        "perception", "attention", "events",
    ),
    "Memory & retrieval": (
        "memory", "activation", "memory_stream", "embeddings",
        "vector_memory", "hybrid_retrieval", "rag", "persistence",
        "sqlite_memory", "consolidation", "episodic_control",
        "retrieval_metrics",
    ),
    "World model, planning & search": (
        "world_model", "cognitive_map", "planner", "htn",
        "planning_search", "search", "simulation", "options",
        "predictive",
    ),
    "Learning & adaptation": (
        "learning", "procedural", "curriculum", "learning_progress",
        "continual_eval", "generalization", "concepts", "abstraction",
    ),
    "Motivation, goals & metacognition": (
        "drives", "curiosity", "goal_management", "uncertainty",
        "metacognition", "configurator", "compute_allocation",
        "self_model", "reflection",
    ),
    "Reasoning & language": (
        "reasoner", "inference", "language", "theory_of_mind",
        "verification", "cost_critic",
    ),
    "LLM & tools": (
        "llm", "llm_backend", "tools", "tool_agent", "tool_firewall",
    ),
    "Safety, observability & evaluation": (
        "safety", "safety_eval", "tracing", "evaluation", "benchmarks",
        "environments", "trajectory",
    ),
    "Social": (
        "multi_agent",
    ),
}

_CATEGORY_OF = {stem: cat for cat, stems in CATEGORIES.items() for stem in stems}


@dataclass
class ModuleInfo:
    """One catalogued module, as extracted from its source file."""

    stem: str               # file stem, e.g. "memory" ("__init__" for the package)
    dotted: str             # import name, e.g. "agi_core.memory"
    path: str               # repo-relative POSIX path, e.g. "src/agi_core/memory.py"
    category: str
    summary: str            # one line; "—" marker if undocumented
    documented: bool        # False when no docstring was found anywhere
    public_api: list[str] = field(default_factory=list)
    internal_deps: list[str] = field(default_factory=list)
    lines: int = 0


def _first_paragraph(docstring: str | None) -> str:
    if not docstring:
        return ""
    paragraph = docstring.strip().split("\n\n", 1)[0]
    return " ".join(paragraph.split())


def _summary(tree: ast.Module) -> tuple[str, bool]:
    """Module docstring first paragraph, else first documented public def."""
    line = _first_paragraph(ast.get_docstring(tree))
    if line:
        return line, True
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                continue
            line = _first_paragraph(ast.get_docstring(node))
            if line:
                return f"{line} (from `{node.name}`; no module docstring yet)", True
    return "— (no module docstring yet)", False


def _public_api(tree: ast.Module) -> list[str]:
    api = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    ]
    if api:
        return api
    # Re-export modules (e.g. __init__) define no classes/functions of
    # their own; fall back to a literal __all__ if there is one.
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                return []
            if isinstance(value, (list, tuple)):
                return [str(item) for item in value]
    return []


def _internal_deps(tree: ast.Module, known_stems: set[str], own_stem: str) -> list[str]:
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:  # relative: from .memory import ... / from . import memory
                if node.module:
                    deps.add(node.module.split(".")[0])
                else:
                    deps.update(alias.name.split(".")[0] for alias in node.names)
            elif node.module == PACKAGE:
                deps.update(alias.name.split(".")[0] for alias in node.names)
            elif node.module and node.module.startswith(PACKAGE + "."):
                deps.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(PACKAGE + "."):
                    deps.add(alias.name.split(".")[1])
    return sorted((deps & known_stems) - {own_stem})


def collect_modules(src_dir: Path = DEFAULT_SRC, root: Path = ROOT) -> list[ModuleInfo]:
    """Parse every module under *src_dir* (recursively), sorted by stem."""
    src_dir = Path(src_dir)
    files = sorted(src_dir.rglob("*.py"), key=lambda p: (p.stem, str(p)))
    known_stems = {p.stem for p in files}
    modules: list[ModuleInfo] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        summary, documented = _summary(tree)
        try:
            rel = path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            rel = path.as_posix()
        dotted = PACKAGE if path.stem == "__init__" else f"{PACKAGE}.{path.stem}"
        modules.append(ModuleInfo(
            stem=path.stem,
            dotted=dotted,
            path=rel,
            category=_CATEGORY_OF.get(path.stem, UNCATEGORISED),
            summary=summary,
            documented=documented,
            public_api=_public_api(tree),
            internal_deps=_internal_deps(tree, known_stems, path.stem),
            lines=len(text.splitlines()),
        ))
    return modules


def _cell(text: str) -> str:
    """Make *text* safe for a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def render_catalogue(modules: list[ModuleInfo]) -> str:
    """Render the full ``docs/MODULES.md`` content (deterministic)."""
    total_lines = sum(m.lines for m in modules)
    undocumented = [m.stem for m in modules if not m.documented]
    out: list[str] = [
        "# Module catalogue",
        "",
        "<!-- GENERATED FILE — do not edit by hand.",
        "     Regenerate: python3 scripts/generate_module_catalogue.py",
        "     Verify:     python3 scripts/generate_module_catalogue.py --check -->",
        "",
        f"Every module under `src/{PACKAGE}/`, generated from the source by",
        "[`scripts/generate_module_catalogue.py`](../scripts/generate_module_catalogue.py)",
        "(AST parsing only; nothing is imported). Summaries are the first paragraph of",
        "each module docstring, falling back to the first documented public",
        "class/function. Start from the [documentation index](INDEX.md) for",
        "narrative guides; this page is the reference map.",
        "",
        f"**{len(modules)} modules · {total_lines:,} lines of Python**"
        + (f" · undocumented so far: {', '.join(f'`{s}`' for s in undocumented)}"
           if undocumented else " · every module documented"),
        "",
    ]
    by_category: dict[str, list[ModuleInfo]] = {}
    for module in modules:
        by_category.setdefault(module.category, []).append(module)
    ordered = [c for c in CATEGORIES if c in by_category]
    if UNCATEGORISED in by_category:
        ordered.append(UNCATEGORISED)
    for category in ordered:
        group = sorted(by_category[category], key=lambda m: m.stem)
        out += [f"## {category} ({len(group)})", ""]
        out += ["| Module | Summary | Public API | Depends on | Lines |",
                "|---|---|---|---|---:|"]
        for m in group:
            api = ", ".join(f"`{name}`" for name in m.public_api) or "—"
            deps = ", ".join(f"`{d}`" for d in m.internal_deps) or "—"
            out.append(
                f"| [`{m.dotted}`](../{m.path}) | {_cell(m.summary)} "
                f"| {_cell(api)} | {_cell(deps)} | {m.lines} |"
            )
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help="package directory to catalogue (default: src/agi_core)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="catalogue file to write (default: docs/MODULES.md)")
    parser.add_argument("--check", action="store_true",
                        help="exit 1 instead of writing if the output is stale")
    args = parser.parse_args(argv)

    rendered = render_catalogue(collect_modules(args.src))
    if args.check:
        current = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        if current != rendered:
            print(f"{args.output} is stale; run "
                  "python3 scripts/generate_module_catalogue.py", file=sys.stderr)
            return 1
        print(f"{args.output} is up to date")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"wrote {args.output} ({len(rendered.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
