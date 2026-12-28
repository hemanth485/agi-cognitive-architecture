"""Tests for scripts/final_audit.py (see docs/AUDIT.md).

Fast by construction: ``run_audit`` takes an injectable runner, so
almost every test uses a fake that records commands instead of
spawning the real examples/benchmarks (the audit itself takes a few
seconds; the test suite must not).  The only real subprocesses are
``sys.executable -c ...`` one-liners and ``main()`` against a minimal
tree whose "examples"/"benchmarks" are one-line scripts.

Fixture-free on purpose (same style as test_release_check.py): these
run under pytest and under a plain import-and-call runner.  scripts/
is not a package, so the audit is loaded by path.  Fake secrets are
assembled by concatenation so this file contains no credential-shaped
literal and the real-repository secret scan can include it.
"""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "final_audit", ROOT / "scripts" / "final_audit.py")
final_audit = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = final_audit
_spec.loader.exec_module(final_audit)


def _write_tree(tmp, examples=("alpha.py", "beta.py"), dashboard=True,
                extra=None):
    """Minimal auditable tree under tmp; return its Path.

    Example/benchmark bodies are valid one-liners so ``main()`` can run
    them for real; with the fake runner their content is irrelevant.
    """
    root = Path(tmp)
    (root / "examples").mkdir(parents=True)
    for name in examples:
        (root / "examples" / name).write_text(
            "print('ok')\n", encoding="utf-8")
    (root / "benchmarks").mkdir()
    for name in ("run_benchmarks.py", "ablations.py", "perf_retrieval.py"):
        (root / "benchmarks" / name).write_text(
            "print('ok')\n", encoding="utf-8")
    if dashboard:
        (root / "dashboard").mkdir()
        (root / "dashboard" / "index.html").write_text(
            '<link rel="stylesheet" href="styles.css">\n'
            '<script src="data.js"></script>\n'
            '<script src="app.js"></script>\n', encoding="utf-8")
        for name in ("styles.css", "app.js", "data.js",
                     "generate_data.py"):
            (root / "dashboard" / name).write_text(
                "/* placeholder */\n", encoding="utf-8")
    for rel, content in (extra or {}).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


class FakeRunner:
    """Records commands; fails/times out those matching a substring."""

    def __init__(self, fail_on=(), timeout_on=()):
        self.calls = []  # (command, cwd, timeout, env)
        self.fail_on = fail_on
        self.timeout_on = timeout_on

    def __call__(self, command, cwd, timeout, env):
        self.calls.append((list(command), cwd, timeout, env))
        joined = " ".join(command)
        if any(marker in joined for marker in self.timeout_on):
            return final_audit.CommandResult(
                returncode=None, timed_out=True, stderr="too slow")
        if any(marker in joined for marker in self.fail_on):
            return final_audit.CommandResult(
                returncode=3, stderr="boom-marker-must-not-be-echoed")
        return final_audit.CommandResult(returncode=0, stdout="ok\n")


def _names(report):
    return [check.name for check in report.checks]


# --- happy path, via the fake runner ---------------------------------------


def test_audit_passes_and_runs_everything_in_order():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_tree(tmp)
        runner = FakeRunner()
        report = final_audit.run_audit(
            root, timeout=7, runner=runner,
            base_env={"PATH": "/usr/bin", "AGI_LLM_MODEL": "x",
                      "SOME_API_KEY": "x", "MY_SECRET_VALUE": "x"})
        assert report.ok, [(c.name, c.detail) for c in report.failures]
        # Examples discovered by glob, sorted; then the 3 benchmarks.
        scripts = [Path(cmd[1]).name for cmd, *_ in runner.calls]
        assert scripts == ["alpha.py", "beta.py", "run_benchmarks.py",
                           "ablations.py", "perf_retrieval.py"], scripts
        assert all(cmd[0] == sys.executable for cmd, *_ in runner.calls)
        assert all(cwd == root and timeout == 7
                   for _, cwd, timeout, _ in runner.calls)
        # Cheapest honest benchmark modes, results kept out of the tree.
        bench = {Path(cmd[1]).name: cmd for cmd, *_ in runner.calls[2:]}
        assert bench["run_benchmarks.py"][2:4] == ["--repeats", "1"]
        out = Path(bench["run_benchmarks.py"][bench["run_benchmarks.py"]
                                              .index("--out") + 1])
        assert out.name == "results.json" and root not in out.parents
        assert bench["perf_retrieval.py"][2:] == ["--quick"]
        # Environment: repo src first on PYTHONPATH, no credentials or
        # provider config leak into audited subprocesses.
        env = runner.calls[0][3]
        assert env["PYTHONPATH"].split(":")[0] == str(root / "src") \
            or env["PYTHONPATH"].split(";")[0] == str(root / "src")
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert "AGI_LLM_MODEL" not in env
        assert "SOME_API_KEY" not in env and "MY_SECRET_VALUE" not in env
        # Dashboard + secrets sections ran too.
        assert "dashboard/index.html" in _names(report)
        assert "dashboard/index.html references app.js" in _names(report)
        assert "secrets" in _names(report)
        assert report.to_dict()["ok"] is True


def test_audit_env_strips_credentials_and_keeps_the_rest():
    env = final_audit.audit_env(Path("/repo"), base={
        "PATH": "/usr/bin", "PYTHONPATH": "/elsewhere",
        "AGI_LLM_BASE_URL": "x", "GH_TOKEN": "x", "DB_PASSWORD": "x"})
    assert env["PATH"] == "/usr/bin"
    assert env["PYTHONPATH"].startswith("/repo/src")
    assert env["PYTHONPATH"].endswith("/elsewhere")
    for key in ("AGI_LLM_BASE_URL", "GH_TOKEN", "DB_PASSWORD"):
        assert key not in env


# --- failures are reported, never echoed, and do not stop the audit --------


def test_example_and_benchmark_failures_and_timeout():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_tree(tmp)
        runner = FakeRunner(fail_on=("beta.py",),
                            timeout_on=("ablations.py",))
        report = final_audit.run_audit(root, timeout=5, runner=runner,
                                       base_env={})
        assert not report.ok
        failed = {c.name: c.detail for c in report.failures}
        assert "exit 3" in failed["example examples/beta.py"]
        assert "PYTHONPATH=src python3 examples/beta.py" \
            in failed["example examples/beta.py"]
        assert "timed out after 5s" in failed[
            "benchmark benchmarks/ablations.py"]
        # Subprocess output is never echoed into the report.
        assert all("boom-marker" not in c.detail for c in report.checks)
        # Later sections still ran despite the failures.
        assert "secrets" in _names(report)
        assert report.to_dict()["ok"] is False


def test_missing_examples_and_benchmark_script_fail_cleanly():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_tree(tmp, examples=())
        (root / "benchmarks" / "ablations.py").unlink()
        runner = FakeRunner()
        report = final_audit.run_audit(root, runner=runner, base_env={})
        failed = {c.name: c.detail for c in report.failures}
        assert "no examples/*.py" in failed["examples"]
        assert "is missing" in failed["benchmark benchmarks/ablations.py"]
        # The missing benchmark was reported, not executed.
        assert all("ablations.py" not in " ".join(cmd)
                   for cmd, *_ in runner.calls)


def test_dashboard_missing_empty_and_unreferenced_files():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_tree(tmp)
        (root / "dashboard" / "data.js").unlink()
        (root / "dashboard" / "styles.css").write_text("", encoding="utf-8")
        (root / "dashboard" / "index.html").write_text(
            '<link rel="stylesheet" href="styles.css">\n'
            '<script src="data.js"></script>\n', encoding="utf-8")
        report = final_audit.AuditReport()
        final_audit.check_dashboard(root, report)
        failed = {c.name: c.detail for c in report.failures}
        assert failed["dashboard/data.js"] == "missing"
        assert failed["dashboard/styles.css"] == "empty file"
        assert "dashboard/index.html references app.js" in failed
        assert "dashboard/app.js" not in failed  # exists, just unloaded


def test_secret_and_env_file_fail_without_showing_the_value():
    fake = "sk-" + "a1" * 12  # assembled: no credential-shaped literal
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_tree(tmp, extra={
            "notes.txt": "key is %s\n" % fake,
            ".env": "SOMETHING=1\n",
        })
        report = final_audit.run_audit(root, runner=FakeRunner(),
                                       base_env={})
        secret_failures = [c for c in report.failures
                           if c.name == "secrets"]
        assert len(secret_failures) == 2, secret_failures
        assert all(fake not in c.detail for c in report.checks)
        details = " ".join(c.detail for c in secret_failures)
        assert "notes.txt:1" in details and ".env" in details


# --- the real runner and CLI, on one-liners only ----------------------------


def test_default_runner_exit_codes_and_timeout():
    ok = final_audit.default_runner(
        [sys.executable, "-c", "print('hi')"], ROOT, 10, {})
    assert ok.returncode == 0 and ok.stdout.strip() == "hi"
    bad = final_audit.default_runner(
        [sys.executable, "-c", "raise SystemExit(4)"], ROOT, 10, {})
    assert bad.returncode == 4 and not bad.timed_out
    slow = final_audit.default_runner(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        ROOT, 0.2, {})
    assert slow.timed_out and slow.returncode is None


def test_main_json_and_exit_codes_on_minimal_tree():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_tree(tmp)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = final_audit.main(["--root", str(root), "--json"])
        assert code == 0
        payload = json.loads(out.getvalue())
        assert payload["ok"] is True and len(payload["checks"]) >= 10
        # Break an example: exit 1, failure named, summary printed.
        (root / "examples" / "alpha.py").write_text(
            "raise SystemExit(2)\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = final_audit.main(["--root", str(root), "--quiet"])
        assert code == 1
        assert "FAIL  example examples/alpha.py" in out.getvalue()
        assert "FAILED  final audit:" in out.getvalue()


# --- real repository invariants (light: no example/benchmark execution) ----


def test_real_repository_dashboard_and_secrets_pass():
    report = final_audit.AuditReport()
    final_audit.check_dashboard(ROOT, report)
    final_audit.check_secrets(ROOT, report)
    assert report.ok, [(c.name, c.detail) for c in report.failures]
    # Discovery inputs exist, so a real audit has something to run.
    assert sorted((ROOT / "examples").glob("*.py"))
    for _label, command in final_audit.benchmark_commands(
            ROOT, Path(tempfile.gettempdir())):
        assert Path(command[1]).is_file(), command
