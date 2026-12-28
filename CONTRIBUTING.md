# Contributing

Thanks for helping build inspectable agent research.

## Setup
```bash
git clone https://github.com/hemanth485/agi-cognitive-architecture
cd agi-cognitive-architecture
PYTHONPATH=src python -m pytest -q  # or: pip install -e .[dev]
```

## Rules
- Honest claims only: no AGI-achieved, adoption, or benchmark hype without evidence.
- New modules need tests + docs; keep dependencies optional and provider-agnostic.
- No API keys or secrets in commits. Use environment variables.
- Small, focused PRs with a clear research rationale and citations where relevant.
