"""Tests for scripts/check_release.py (see docs/RELEASE.md).

Fixture-free on purpose (same style as test_module_catalogue.py):
these run under pytest and under a plain import-and-call runner.
scripts/ is not a package, so the checker is loaded by path.

Fake secrets are assembled by concatenation, like test_edge_cases.py,
so this file itself contains no credential-shaped literal and the
real-repository scan below can include it.
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_release", ROOT / "scripts" / "check_release.py")
check_release = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = check_release
_spec.loader.exec_module(check_release)


def _write_repo(tmp, version="1.2.3", changelog_heading=None, readme=None,
                extra=None):
    """Create a minimal releasable tree under tmp; return its Path."""
    root = Path(tmp)
    (root / "src" / "agi_core").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "%s"\n' % version,
        encoding="utf-8")
    (root / "src" / "agi_core" / "__init__.py").write_text(
        '__version__ = "%s"\n' % version, encoding="utf-8")
    (root / "CITATION.cff").write_text(
        "cff-version: 1.2.0\nversion: %s\n" % version, encoding="utf-8")
    heading = changelog_heading or ("## %s" % version)
    (root / "CHANGELOG.md").write_text(
        "# Changelog\n\n%s\n- Something changed\n" % heading,
        encoding="utf-8")
    (root / "docs" / "GUIDE.md").write_text("# Guide\n", encoding="utf-8")
    (root / "README.md").write_text(
        readme if readme is not None
        else "# Demo\n\nSee [the guide](docs/GUIDE.md).\n",
        encoding="utf-8")
    for rel, content in (extra or {}).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def _errors(root):
    return check_release.run_checks(root).errors


# --- real repository invariants -------------------------------------------

def test_real_repository_passes_release_checks():
    report = check_release.run_checks(ROOT)
    assert report.errors == []
    assert len(set(report.versions.values())) == 1, report.versions


def test_cli_returns_zero_on_real_repository():
    assert check_release.main(["--root", str(ROOT), "--quiet"]) == 0


# --- version consistency ----------------------------------------------------

def test_consistent_versions_pass_including_unreleased_heading():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(tmp, changelog_heading="## Unreleased (1.2.3)")
        assert _errors(root) == []


def test_each_version_source_mismatch_is_reported():
    edits = {
        "pyproject.toml": '[project]\nname = "demo"\nversion = "9.9.9"\n',
        "src/agi_core/__init__.py": '__version__ = "9.9.9"\n',
        "CITATION.cff": "cff-version: 1.2.0\nversion: 9.9.9\n",
        "CHANGELOG.md": "# Changelog\n\n## 9.9.9\n- Other\n",
    }
    for rel, content in edits.items():
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(tmp, extra={rel: content})
            errors = _errors(root)
            assert any("disagree" in e and "9.9.9" in e for e in errors), (
                rel, errors)


def test_missing_or_unparseable_version_source_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(tmp, extra={"CITATION.cff": "title: Demo\n"})
        assert any("CITATION.cff" in e for e in _errors(root))
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(tmp)
        (root / "CHANGELOG.md").unlink()
        assert any("CHANGELOG.md" in e for e in _errors(root))


def test_changelog_dated_and_v_prefixed_headings_parse():
    assert check_release._changelog_version(
        "# Changelog\n\n## v1.2.3 - 2026-12-28\n") == "1.2.3"
    assert check_release._changelog_version(
        "# Changelog\n\n## Unreleased\n\n## 1.2.3\n") == "1.2.3"


# --- secret scan --------------------------------------------------------------

# Assembled so no credential-shaped literal exists in this file.
_FAKE_SECRETS = [
    "sk-" + "Zq9Wm4Xk7Lp2Rt8Vn5Hs3Jd6",
    "sk-ant-" + "Zq9Wm4Xk7Lp2Rt8Vn5Hs3Jd6",
    "ghp_" + "Zq9Wm4Xk7Lp2Rt8Vn5Hs3Jd6Fy1",
    "github_pat_" + "Zq9Wm4Xk7Lp2Rt8Vn5Hs3Jd6",
    "AKIA" + "ZQ9WM4XK7LP2RT8V",
    "xoxb-" + "Zq9Wm4Xk7Lp2",
    "AIza" + "Zq9Wm4Xk7Lp2Rt8Vn5Hs3Jd6Fy1Bc4Xe7Gk",
    "-----BEGIN " + "PRIVATE KEY-----",
    "Bearer " + "Zq9Wm4Xk7Lp2Rt8Vn5Hs3Jd6",
    "api_" + 'key = "Zq9Wm4Xk7Lp2Rt8Vn5"',
    "pass" + 'word: "Zq9Wm4Xk7Lp2Rt8Vn5"',
]


def test_known_secret_shapes_are_flagged_without_leaking_the_value():
    for fake in _FAKE_SECRETS:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(tmp, extra={"notes.txt": fake + "\n"})
            errors = _errors(root)
            assert any(e.startswith("secrets: notes.txt:1") for e in errors), (
                fake[:12], errors)
            assert fake not in " ".join(errors)


def test_placeholders_env_lookups_and_short_fakes_are_not_flagged():
    benign = "\n".join([
        'api_key = os.environ.get("OPENAI_API_KEY")',
        "AGI_LLM_API_KEY=<your-key-here>",
        'password = "changeme-please-now"',
        'secret = "sk-1234567890abcdef"',   # redaction-test dummy
        'token = "aaaaaaaaaaaaaaaaaaaa"',   # single repeated character
        "the token count is high",          # prose, no assignment
        "Bearer abc123",                    # too short to be a token
    ]) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(tmp, extra={"notes.txt": benign})
        assert _errors(root) == []


def test_env_files_are_flagged_but_example_is_allowed():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(tmp, extra={".env": "FOO=bar\n",
                                       ".env.example": "FOO=\n"})
        errors = _errors(root)
        assert any(e.startswith("secrets: .env looks") for e in errors), errors
        assert not any(e.startswith("secrets: .env.example")
                       for e in errors), errors


def test_vendored_and_cache_dirs_are_not_scanned():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(tmp, extra={
            ".git/config": _FAKE_SECRETS[0] + "\n",
            "__pycache__/x.txt": _FAKE_SECRETS[0] + "\n",
        })
        assert _errors(root) == []


# --- README links -------------------------------------------------------------

def test_broken_readme_link_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(
            tmp, readme="# Demo\n\n[missing](docs/NOPE.md)\n")
        assert any("docs/NOPE.md" in e for e in _errors(root))


def test_external_anchor_titled_and_fragment_links_are_handled():
    readme = (
        "# Demo\n\n"
        "[site](https://example.com/page) [mail](mailto:a@example.com) "
        "[top](#demo) [guide](docs/GUIDE.md#setup) "
        '[titled](docs/GUIDE.md "The guide") '
        "[angled](<docs/GUIDE.md>)\n")
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(tmp, readme=readme)
        assert _errors(root) == []


def test_readme_link_escaping_the_repository_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(tmp, readme="# Demo\n\n[out](../outside.md)\n")
        assert any("outside the repository" in e for e in _errors(root))


def test_cli_returns_one_on_failure():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_repo(tmp, readme="# Demo\n\n[x](gone.md)\n")
        assert check_release.main(["--root", str(root), "--quiet"]) == 1
