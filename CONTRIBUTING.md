# Contributing

Thanks for your interest. This is a research scaffold: small,
testable mechanisms over grand claims.

## Setup
```bash
python -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/python -m pytest
```

## Guidelines
- Every new module needs tests and a docstring citing its research
  source (add it to docs/RESEARCH.md).
- Keep modules replaceable behind small interfaces.
- No capability claims without a reproducible evaluation task,
  sample size, and failure cases.
- Safety checks are deterministic code, never only a prompt.
