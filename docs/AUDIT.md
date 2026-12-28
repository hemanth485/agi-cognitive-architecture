# Final audit

The last gate before calling a tree done:

```bash
python3 scripts/final_audit.py
```

A green `python -m pytest` proves the library behaves; it does not by
itself prove that the things a visitor actually runs still run. The
final audit ([`scripts/final_audit.py`](../scripts/final_audit.py),
stdlib-only) checks exactly those four things and exits 0 only if
every check passes (1 otherwise). On this repository it takes a few
seconds.

## What it checks

| Section | Check | How |
|---|---|---|
| Examples run | Every `examples/*.py` exits 0 | Discovered by glob (a new example is audited automatically), each run as a subprocess with `PYTHONPATH=src` |
| Benchmarks run | All three benchmark entry points exit 0 | `benchmarks/run_benchmarks.py --repeats 1`, `benchmarks/ablations.py`, `benchmarks/perf_retrieval.py --quick` — see [benchmarks](../benchmarks/README.md) |
| Dashboard files exist | `dashboard/index.html`, `styles.css`, `app.js`, `data.js`, `generate_data.py` present and non-empty, and `index.html` still references `styles.css`, `data.js` and `app.js` | File checks only; no browser is launched — see [DASHBOARD.md](DASHBOARD.md) |
| No secrets | No known credential shapes, hard-coded secret assignments or stray `.env` files anywhere in the tree | The exact scanner from `scripts/check_release.py`, loaded by path so the two gates cannot drift apart; findings print `path:line` and the pattern name, never the value |

## Safety properties

- **Offline and key-free.** Subprocesses inherit the environment
  minus anything that looks like a credential (`*API_KEY*`,
  `*SECRET*`, `*TOKEN*`, `*PASSWORD*`) and minus all `AGI_LLM_*`
  settings, so examples run on the mock backend and cannot call a
  real provider — even on a maintainer machine with keys configured.
  Standard input is closed, so nothing can block waiting for input.
- **Read-only towards the repository.** `run_benchmarks.py` output is
  redirected to a temporary directory (the committed
  `benchmarks/results.json` / `results.md` are never overwritten),
  the other benchmarks write nothing unless asked, and
  `PYTHONDONTWRITEBYTECODE=1` keeps `__pycache__` out of the tree.
- **Bounded.** Each subprocess has a timeout (default 60 seconds,
  `--timeout N` to change). A timeout is reported as a failure, not
  a hang.
- **No output echo.** Subprocess stdout/stderr is captured but never
  printed — a failing program could print anything, including a
  credential. A failure instead names the exact command to re-run by
  hand, e.g. `PYTHONPATH=src python3 examples/rag_demo.py`.

## Options

```bash
python3 scripts/final_audit.py              # audit this repo
python3 scripts/final_audit.py --root PATH  # audit another tree
python3 scripts/final_audit.py --timeout 30 # per-command timeout (s)
python3 scripts/final_audit.py --json       # machine-readable report
python3 scripts/final_audit.py --quiet      # failures + summary only
```

## What it does not prove

- **Benchmark numbers.** `--repeats 1` and `--quick` are smoke runs:
  they prove the entry points execute, not that the committed results
  still reproduce. Re-run the full commands in
  [benchmarks](../benchmarks/README.md) to refresh or verify numbers;
  perf timings are machine-dependent either way.
- **Dashboard behaviour.** Files existing and being referenced does
  not prove the page renders or the playground works — open
  `dashboard/index.html` in a browser for that.
- **Absence of secrets.** The scanner is a tripwire for known
  credential shapes, not a guarantee; novel formats and split-up
  secrets can evade it. Keep GitHub secret scanning / push protection
  enabled as the second line of defence (see [RELEASE.md](RELEASE.md)).
  If a finding was ever a real credential, rotate it — deleting the
  line is not enough.
- **Correctness.** Examples exiting 0 does not mean their output is
  right; that is what the test suite is for.

## Where it fits

Run all three gates before a release or a "done" claim; they cover
different failure modes and none subsumes the others:

```bash
python -m pytest                  # library behaviour
python3 scripts/check_release.py  # version consistency, secrets, README links
python3 scripts/final_audit.py    # examples + benchmarks run, dashboard, secrets
```

`tests/test_final_audit.py` covers the audit itself with a fake
runner, so the test suite stays fast and never executes the real
examples or benchmarks. Maintenance notes: a new example needs no
audit change (glob discovery), but a new benchmark entry point or
dashboard asset must be added to `benchmark_commands` /
`DASHBOARD_FILES` in `scripts/final_audit.py` — and to this page.
