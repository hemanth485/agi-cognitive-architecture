#!/usr/bin/env python3
"""Final audit: examples run, benchmarks run, dashboard, no secrets.

The last gate before calling a tree done (see ``docs/AUDIT.md``).  It
checks the four things a green unit-test suite does not by itself prove:

1. **Examples run** -- every ``examples/*.py`` is executed as a
   subprocess (``PYTHONPATH=<root>/src``) and must exit 0.  Discovery is
   by glob, so a new example is audited automatically and a broken or
   deleted one cannot hide behind a stale list.
2. **Benchmarks run** -- the three benchmark entry points are executed
   in their cheapest honest mode: ``run_benchmarks.py --repeats 1``
   (output redirected to a temp dir, so the committed
   ``benchmarks/results.json``/``.md`` are never overwritten),
   ``ablations.py`` (prints its report, writes nothing) and
   ``perf_retrieval.py --quick``.  This proves they run; it does not
   re-validate the committed numbers (repeats=1 is a smoke run, and
   the perf numbers are machine-dependent).
3. **Dashboard files exist** -- ``dashboard/index.html``,
   ``styles.css``, ``app.js``, ``data.js`` and ``generate_data.py``
   must be present and non-empty, and ``index.html`` must still
   reference ``styles.css``, ``data.js`` and ``app.js`` (a renamed
   asset otherwise fails silently in the browser).
4. **No secrets** -- the tree is scanned with the exact scanner from
   ``scripts/check_release.py`` (loaded by path, so the two gates can
   never drift apart): known credential shapes, hard-coded secret
   assignments and stray ``.env`` files.  Findings report only
   ``path:line`` and the pattern name, never the matched value.

Safety properties:

* Offline and key-free: subprocesses inherit the environment minus
  anything that looks like a credential (``*API_KEY*``, ``*SECRET*``,
  ``*TOKEN*``, ``*PASSWORD*``) and minus all ``AGI_LLM_*`` settings,
  so examples run on the mock backend and cannot call a real provider
  or spend money.  ``stdin`` is closed, so nothing can block on input.
* Read-only towards the repository: benchmark output goes to a
  temporary directory and ``PYTHONDONTWRITEBYTECODE=1`` keeps
  ``__pycache__`` out of the tree.  (An example that writes files of
  its own would still do so; the shipped ones do not, apart from
  ``persistence_demo.py`` using its own temp dir.)
* Bounded: each subprocess has a timeout (default 60s; the whole
  audit takes a few seconds on this repo).  A timeout is a failure,
  not a hang.
* Subprocess output is never echoed -- a failing program could print
  anything, including a credential it read from somewhere.  Failures
  name the exact command to re-run by hand instead.

Usage::

    python3 scripts/final_audit.py              # audit this repo
    python3 scripts/final_audit.py --root PATH  # audit another tree
    python3 scripts/final_audit.py --timeout 30 # per-command timeout
    python3 scripts/final_audit.py --json       # machine-readable report
    python3 scripts/final_audit.py --quiet      # only print failures

Exit code 0 means every check passed; 1 means at least one failed.
This complements, and does not replace, ``python -m pytest`` and
``scripts/check_release.py`` (version consistency, README links).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TIMEOUT = 60.0

# Dashboard assets that must ship together; index.html must reference
# the first three of the browser-loaded ones (see check_dashboard).
DASHBOARD_FILES = (
    "index.html",
    "styles.css",
    "app.js",
    "data.js",
    "generate_data.py",
)
DASHBOARD_REFERENCES = ("styles.css", "data.js", "app.js")

# Environment keys never passed to audited subprocesses: the audit must
# stay offline/key-free even on a maintainer machine that has real
# provider credentials configured.
_CREDENTIAL_HINTS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD")


@dataclass
class Check:
    """One audit check: a stable name, pass/fail, and a short detail."""

    name: str
    ok: bool
    detail: str = ""


@dataclass
class AuditReport:
    """All checks from one audit run, in execution order."""

    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [check for check in self.checks if not check.ok]

    def add(self, name: str, ok: bool, detail: str = "") -> Check:
        check = Check(name=name, ok=ok, detail=detail)
        self.checks.append(check)
        return check

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checks": [
                {"name": c.name, "ok": c.ok, "detail": c.detail}
                for c in self.checks
            ],
        }


@dataclass
class CommandResult:
    """Outcome of one audited subprocess (output kept, never printed)."""

    returncode: Optional[int]  # None if the command could not start
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


# A runner executes argv in cwd with env, honouring timeout seconds.
# Tests inject a fake so the suite stays fast and subprocess-free.
Runner = Callable[[Sequence[str], Path, float, dict], CommandResult]


def default_runner(command: Sequence[str], cwd: Path, timeout: float,
                   env: dict) -> CommandResult:
    """Run one command, capturing output; never raise for its failure."""
    try:
        proc = subprocess.run(
            list(command), cwd=str(cwd), env=env, timeout=timeout,
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            returncode=None, timed_out=True,
            stdout=exc.stdout or "", stderr=exc.stderr or "")
    except OSError as exc:  # e.g. interpreter/script not executable
        return CommandResult(returncode=None, stderr=str(exc))
    return CommandResult(returncode=proc.returncode,
                         stdout=proc.stdout, stderr=proc.stderr)


def audit_env(root: Path, base: Optional[dict] = None) -> dict:
    """Subprocess environment: repo on PYTHONPATH, no credentials."""
    env = dict(os.environ if base is None else base)
    for key in list(env):
        upper = key.upper()
        if upper.startswith("AGI_LLM_") or any(
                hint in upper for hint in _CREDENTIAL_HINTS):
            del env[key]
    src = str(root / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src + (os.pathsep + existing if existing else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_one(report: AuditReport, name: str, command: Sequence[str],
             root: Path, timeout: float, env: dict, runner: Runner,
             rerun_hint: str) -> None:
    start = time.monotonic()
    result = runner(command, root, timeout, env)
    elapsed = time.monotonic() - start
    if result.timed_out:
        report.add(name, False,
                   f"timed out after {timeout:g}s; re-run: {rerun_hint}")
    elif result.returncode == 0:
        report.add(name, True, f"exit 0 in {elapsed:.2f}s")
    elif result.returncode is None:
        report.add(name, False,
                   f"could not start; re-run: {rerun_hint}")
    else:
        report.add(name, False,
                   f"exit {result.returncode}; re-run: {rerun_hint}")


# --- 1. examples -----------------------------------------------------------


def check_examples(root: Path, report: AuditReport, timeout: float,
                   env: dict, runner: Runner) -> None:
    examples_dir = root / "examples"
    examples = sorted(examples_dir.glob("*.py")) if examples_dir.is_dir() \
        else []
    if not examples:
        report.add("examples", False,
                   "no examples/*.py found (missing or empty examples/)")
        return
    for path in examples:
        rel = path.relative_to(root).as_posix()
        _run_one(
            report, f"example {rel}",
            [sys.executable, str(path)], root, timeout, env, runner,
            rerun_hint=f"PYTHONPATH=src python3 {rel}")


# --- 2. benchmarks ---------------------------------------------------------


def benchmark_commands(root: Path, out_dir: Path) -> list[tuple[str, list]]:
    """(label, argv) for each benchmark entry point, cheapest mode.

    ``run_benchmarks.py`` writes results next to its ``--out`` path, so
    it is pointed at a temp dir: the audit must never overwrite the
    committed results.  The other two write nothing unless asked.
    """
    python = sys.executable
    bench = root / "benchmarks"
    return [
        ("benchmarks/run_benchmarks.py --repeats 1",
         [python, str(bench / "run_benchmarks.py"), "--repeats", "1",
          "--out", str(out_dir / "results.json")]),
        ("benchmarks/ablations.py",
         [python, str(bench / "ablations.py")]),
        ("benchmarks/perf_retrieval.py --quick",
         [python, str(bench / "perf_retrieval.py"), "--quick"]),
    ]


def check_benchmarks(root: Path, report: AuditReport, timeout: float,
                     env: dict, runner: Runner) -> None:
    with tempfile.TemporaryDirectory(prefix="final-audit-") as tmp:
        for label, command in benchmark_commands(root, Path(tmp)):
            script = Path(command[1])
            if not script.is_file():
                report.add(f"benchmark {label}", False,
                           f"{script.relative_to(root).as_posix()} "
                           "is missing")
                continue
            _run_one(report, f"benchmark {label}", command, root,
                     timeout, env, runner,
                     rerun_hint=f"PYTHONPATH=src python3 {label}")


# --- 3. dashboard ----------------------------------------------------------


def check_dashboard(root: Path, report: AuditReport) -> None:
    dashboard = root / "dashboard"
    for name in DASHBOARD_FILES:
        path = dashboard / name
        if not path.is_file():
            report.add(f"dashboard/{name}", False, "missing")
        elif path.stat().st_size == 0:
            report.add(f"dashboard/{name}", False, "empty file")
        else:
            report.add(f"dashboard/{name}", True,
                       f"{path.stat().st_size} bytes")
    index = dashboard / "index.html"
    if index.is_file():
        text = index.read_text(encoding="utf-8", errors="replace")
        for ref in DASHBOARD_REFERENCES:
            referenced = f'"{ref}"' in text or f"'{ref}'" in text
            report.add(
                f"dashboard/index.html references {ref}", referenced,
                "" if referenced else
                "not referenced; the browser would load without it")


# --- 4. secrets (scanner shared with scripts/check_release.py) -------------


def _load_check_release():
    """Load the sibling release checker by path (scripts/ is no package)."""
    path = Path(__file__).resolve().parent / "check_release.py"
    spec = importlib.util.spec_from_file_location("check_release", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


def check_secrets(root: Path, report: AuditReport) -> None:
    check_release = _load_check_release()
    release_report = check_release.Report()
    check_release.check_secrets(root, release_report)
    if release_report.ok:
        report.add("secrets", True,
                   "no credential shapes, hard-coded secret assignments "
                   "or stray .env files (check_release scanner)")
    else:
        for error in release_report.errors:
            # Already value-free: "secrets: path:line matches pattern".
            report.add("secrets", False, error)


# --- driver ----------------------------------------------------------------


def run_audit(root: Path, timeout: float = DEFAULT_TIMEOUT,
              runner: Runner = default_runner,
              base_env: Optional[dict] = None) -> AuditReport:
    """Run all four audit sections against ``root``; never raises for
    a failed check (a missing tree simply fails every section)."""
    root = Path(root)
    report = AuditReport()
    env = audit_env(root, base_env)
    check_examples(root, report, timeout, env, runner)
    check_benchmarks(root, report, timeout, env, runner)
    check_dashboard(root, report)
    check_secrets(root, report)
    return report


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Final audit: run every example and benchmark, "
                    "verify dashboard files, scan for secrets.")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="repository root (default: this repo)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                        help="per-command timeout in seconds "
                             f"(default: {DEFAULT_TIMEOUT:g})")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    parser.add_argument("--quiet", action="store_true",
                        help="only print failures (and the summary)")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    report = run_audit(args.root, timeout=args.timeout)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for check in report.checks:
            if check.ok and args.quiet:
                continue
            status = "PASS" if check.ok else "FAIL"
            suffix = f" -- {check.detail}" if check.detail else ""
            print(f"{status}  {check.name}{suffix}")
        passed = len(report.checks) - len(report.failures)
        print(f"{'OK' if report.ok else 'FAILED'}  final audit: "
              f"{passed}/{len(report.checks)} checks passed"
              + ("" if report.ok else
                 "; see docs/AUDIT.md for what each check means"))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
