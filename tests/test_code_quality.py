"""Code-quality guards for the 0.5 public modules.

Deliberately dependency-free (no ruff/flake8/mypy required): a small
AST/source check that keeps the newest modules free of tabs and bare
``except:`` clauses, and ensures each carries a module docstring so
readers landing in the file know what it is for.  Scoped to the 0.5
modules; older modules are brought under the same rules separately.
"""
import ast
from pathlib import Path

# Public modules added/expanded in 0.5, relative to src/agi_core/.
MODULES = (
    "llm_backend",
    "tool_agent",
    "vector_memory",
    "rag",
    "hybrid_retrieval",
    "tracing",
    "tool_firewall",
    "server",
    "integrated_agent",
    "sqlite_memory",
)

_PACKAGE = Path(__file__).resolve().parent.parent / "src" / "agi_core"


def _sources():
    for name in MODULES:
        path = _PACKAGE / f"{name}.py"
        assert path.is_file(), f"missing public module: {path}"
        yield name, path.read_text(encoding="utf-8")


def test_no_tabs_in_public_modules():
    offenders = [name for name, source in _sources() if "\t" in source]
    assert not offenders, f"tab characters found in: {offenders}"


def test_no_bare_except_in_public_modules():
    offenders = []
    for name, source in _sources():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                offenders.append(f"{name}.py:{node.lineno}")
    assert not offenders, f"bare except clauses found at: {offenders}"


def test_public_modules_have_docstrings():
    offenders = [
        name for name, source in _sources()
        if not (ast.get_docstring(ast.parse(source)) or "").strip()
    ]
    assert not offenders, f"modules without a docstring: {offenders}"
