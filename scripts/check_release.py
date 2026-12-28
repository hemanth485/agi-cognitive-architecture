#!/usr/bin/env python3
"""Release-readiness checks (stdlib only, offline, read-only).

Verifies the three things that most often drift or leak at release time:

1. **Version consistency** -- ``pyproject.toml`` ``[project] version``,
   ``src/agi_core/__init__.py`` ``__version__``, ``CITATION.cff``
   ``version:`` and the newest ``CHANGELOG.md`` heading (either
   ``## 0.5.0`` or ``## Unreleased (0.5.0)``) must all agree.
2. **No committed secrets** -- every text file in the tree is scanned
   for known credential shapes (OpenAI/Anthropic, GitHub, AWS, Slack,
   Google API keys, private-key blocks, long ``Bearer`` tokens) and
   for hard-coded ``api_key``/``password``/``secret``/... assignments
   with a long quoted literal.  A stray ``.env`` file (other than
   ``.env.example``) is also a failure.  Findings report only
   ``path:line`` and the pattern name -- never the matched value.
3. **README links resolve** -- every local link target in
   ``README.md`` must exist inside the repository.  External URLs,
   ``mailto:`` links and pure ``#anchor`` links are skipped (this
   check is offline); ``#fragment`` suffixes and ``"title"`` parts
   are stripped before resolving.

Deliberate non-goals / known limits:

* This is a tripwire, not a guarantee: novel credential formats and
  short or split-up secrets can evade it.  It complements, and does
  not replace, GitHub secret scanning / push protection.
* Short test fixtures (e.g. ``"sk-" + "a" * 24`` assembled at runtime,
  or a 16-character fake) and obvious placeholders (``example``,
  ``changeme``, ``your-...``, ``<...>``, a single repeated character)
  are not flagged, so the existing redaction tests stay green.
* Nothing is imported from the package and no network is touched, so
  the check is safe to run on an untrusted checkout.

Usage::

    python3 scripts/check_release.py              # check this repo
    python3 scripts/check_release.py --root PATH  # check another tree
    python3 scripts/check_release.py --quiet      # only print failures

Exit code 0 means every check passed; 1 means at least one failed.
See ``docs/RELEASE.md`` for the full manual release checklist.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]

_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")

# --- secret patterns -------------------------------------------------------
# Each pattern is written so the pattern text itself does not match:
# e.g. ``sk-(?:ant-)?[...]`` has ``(`` right after ``sk-``, which is
# outside the character class that must follow a real key.  That lets
# this file (and its tests, which assemble fakes by concatenation)
# be scanned like everything else instead of being exempted.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private-key block",
     re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("OpenAI/Anthropic-style key",
     re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token",
     re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"
                r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("AWS access key id",
     re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token",
     re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Google API key",
     re.compile(r"\bAIza[0-9A-Za-z_-]{35,}\b")),
    ("Bearer token",
     re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{20,}={0,2}")),
)

# Hard-coded assignment with a long quoted literal, e.g.
# ``api_key = "<16+ chars>"``.  Environment lookups
# (``os.environ.get(...)``) and unquoted values never match.
_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret"
    r"|password|passwd|secret)\b\s*[:=]\s*[\"']([^\"'\s]{16,})[\"']")

_PLACEHOLDER_HINTS = (
    "example", "placeholder", "changeme", "change-me", "your-", "your_",
    "dummy", "fake", "redacted", "xxxx", "todo", "insert", "replace",
    # Sequential dummy values used by the redaction tests, e.g.
    # ``secret = "sk-1234567890abcdef"``.
    "123456", "abcdef",
)

_SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".venv", "venv",
    "node_modules", "dist", "build", ".tox", ".eggs",
}
_BINARY_SUFFIXES = {
    ".pyc", ".pyo", ".so", ".dll", ".dylib", ".png", ".jpg", ".jpeg",
    ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz", ".tar", ".whl",
    ".mp3", ".mp4", ".wav", ".woff", ".woff2", ".ttf", ".otf",
}
_MAX_SCAN_BYTES = 1_000_000


@dataclass
class Report:
    """Outcome of a release check: human-readable lines per section."""

    versions: dict[str, str | None] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


# --- version extraction ----------------------------------------------------

def _pyproject_version(text: str) -> str | None:
    """``[project] version`` via tomllib, with a regex fallback (<3.11)."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10: no tomllib
        tomllib = None
    if tomllib is not None:
        try:
            version = tomllib.loads(text).get("project", {}).get("version")
        except Exception:
            return None
        return str(version) if version else None
    section = None
    for line in text.splitlines():
        header = re.match(r"\s*\[([^\]]+)\]", line)
        if header:
            section = header.group(1).strip()
            continue
        if section == "project":
            match = re.match(r'\s*version\s*=\s*["\']([^"\']+)["\']', line)
            if match:
                return match.group(1)
    return None


def _init_version(text: str) -> str | None:
    """``__version__`` literal from ``__init__.py``, parsed, not imported."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if any(isinstance(t, ast.Name) and t.id == "__version__"
                   for t in node.targets):
                return str(node.value.value)
    return None


def _citation_version(text: str) -> str | None:
    match = re.search(r"(?m)^version:\s*[\"']?([^\s\"']+)[\"']?\s*$", text)
    return match.group(1) if match else None


def _changelog_version(text: str) -> str | None:
    """Version in the first ``##`` heading that carries one.

    Accepts ``## 0.5.0``, ``## v0.5.0 - 2026-12-28`` and the
    pre-release form ``## Unreleased (0.5.0)``.
    """
    for line in text.splitlines():
        if line.startswith("## "):
            match = re.search(r"\(?v?(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)\)?",
                              line[3:])
            if match:
                return match.group(1)
    return None


_VERSION_SOURCES = (
    ("pyproject.toml", Path("pyproject.toml"), _pyproject_version),
    ("src/agi_core/__init__.py", Path("src/agi_core/__init__.py"),
     _init_version),
    ("CITATION.cff", Path("CITATION.cff"), _citation_version),
    ("CHANGELOG.md (newest heading)", Path("CHANGELOG.md"),
     _changelog_version),
)


def check_versions(root: Path, report: Report) -> None:
    for label, rel, extract in _VERSION_SOURCES:
        path = root / rel
        if not path.is_file():
            report.versions[label] = None
            report.errors.append(f"version: {label} is missing")
            continue
        version = extract(path.read_text(encoding="utf-8", errors="replace"))
        report.versions[label] = version
        if version is None:
            report.errors.append(
                f"version: could not find a version in {label}")
        elif not _VERSION_RE.match(version):
            report.errors.append(
                f"version: {label} has non-semver version {version!r}")
    found = {v for v in report.versions.values() if v}
    if len(found) > 1:
        detail = ", ".join(f"{label}={version}"
                           for label, version in report.versions.items())
        report.errors.append(f"version: sources disagree ({detail})")


# --- secret scan -----------------------------------------------------------

def _is_placeholder(value: str) -> bool:
    lowered = value.lower()
    if value.startswith("<") or len(set(value)) == 1:
        return True
    return any(hint in lowered for hint in _PLACEHOLDER_HINTS)


def scan_text_for_secrets(text: str) -> list[tuple[int, str]]:
    """Return ``(line_number, pattern_name)`` hits; never the secret."""
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for name, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                hits.append((lineno, name))
        for match in _ASSIGNMENT_RE.finditer(line):
            if not _is_placeholder(match.group(1)):
                hits.append((lineno, "hard-coded secret assignment"))
    return hits


def _iter_scannable_files(root: Path):
    for path in sorted(root.rglob("*")):
        if any(part in _SKIP_DIRS or part.endswith(".egg-info")
               for part in path.relative_to(root).parts):
            continue
        if not path.is_file() or path.suffix.lower() in _BINARY_SUFFIXES:
            continue
        if path.stat().st_size > _MAX_SCAN_BYTES:
            continue
        yield path


def check_secrets(root: Path, report: Report) -> None:
    for path in _iter_scannable_files(root):
        rel = path.relative_to(root).as_posix()
        if path.name == ".env" or (
                path.name.startswith(".env.")
                and path.name != ".env.example"):
            report.errors.append(
                f"secrets: {rel} looks like a real env file; "
                "keep only .env.example (with placeholder values)")
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, name in scan_text_for_secrets(text):
            report.errors.append(
                f"secrets: {rel}:{lineno} matches {name} "
                "(value not shown; rotate it if it was ever real)")


# --- README links ----------------------------------------------------------

_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*(<[^>]+>|[^)\s]+)"
                      r"(?:\s+[\"'][^\"']*[\"'])?\s*\)")
_EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "ftp://", "//")


def readme_link_targets(text: str) -> list[str]:
    """Local link targets in Markdown text (external/anchors dropped)."""
    targets = []
    for raw in _LINK_RE.findall(text):
        target = raw[1:-1] if raw.startswith("<") else raw
        if target.startswith(_EXTERNAL_PREFIXES) or target.startswith("#"):
            continue
        target = unquote(target.split("#", 1)[0])
        if target:
            targets.append(target)
    return targets


def check_readme_links(root: Path, report: Report) -> None:
    readme = root / "README.md"
    if not readme.is_file():
        report.errors.append("readme: README.md is missing")
        return
    root_resolved = root.resolve()
    for target in readme_link_targets(
            readme.read_text(encoding="utf-8", errors="replace")):
        resolved = (root / target).resolve()
        if root_resolved not in resolved.parents and resolved != root_resolved:
            report.errors.append(
                f"readme: link {target!r} points outside the repository")
        elif not resolved.exists():
            report.errors.append(
                f"readme: link target {target!r} does not exist")


# --- driver ----------------------------------------------------------------

def run_checks(root: Path) -> Report:
    report = Report()
    check_versions(root, report)
    check_secrets(root, report)
    check_readme_links(root, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check version consistency, committed secrets and "
                    "README links before a release.")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="repository root (default: this repo)")
    parser.add_argument("--quiet", action="store_true",
                        help="only print failures")
    args = parser.parse_args(argv)

    report = run_checks(args.root)
    if not args.quiet:
        for label, version in report.versions.items():
            print(f"version  {label}: {version or 'NOT FOUND'}")
    for error in report.errors:
        print(f"FAIL     {error}")
    if report.ok:
        if not args.quiet:
            version = next(iter(report.versions.values()), "?")
            print(f"OK       release checks passed for version {version}")
        return 0
    print(f"{len(report.errors)} release check(s) failed; "
          "see docs/RELEASE.md")
    return 1


if __name__ == "__main__":
    sys.exit(main())
