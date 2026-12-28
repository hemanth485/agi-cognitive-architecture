# AGI Cognitive Architecture 0.5.0 — release notes

*Prepared 2026-12-28. Alpha research code.*

> **Honest framing:** this is a modular, inspectable research
> scaffold for general-intelligence agents — not a claim of achieved
> AGI, and not evidence of general intelligence. Several modules are
> deliberately small or toy implementations of the ideas they cite.
> Nothing in this release changes that; what 0.5.0 adds is breadth,
> integration, and measurement — including measured negative results.

These notes do not by themselves publish a release. Before tagging,
the maintainer follows [RELEASE.md](RELEASE.md): finalise the
`CHANGELOG.md` heading, run `python3 scripts/check_release.py` and the
full test suite on a clean tree, then tag `v0.5.0`. There is no PyPI
publication and no CI/release workflow in this repository; a release
is a git tag plus a GitHub Release unless the maintainer decides
otherwise.

## At a glance

| | 0.5.0 |
|---|---|
| Package | `agi-cognitive-architecture` (`agi_core`), version `0.5.0` |
| Python | 3.10+ (`requires-python = ">=3.10"` in `pyproject.toml`) |
| Runtime dependencies | None declared; standard library only, offline by default |
| Default LLM backend | Offline mock — no API key or network needed |
| Modules | 68 modules · 7,023 lines of Python under `src/agi_core/` (including the package `__init__.py`; see the generated [module catalogue](MODULES.md)) |
| Tests | 40 test files · 276 test functions under `tests/` |
| Examples | 14 runnable offline demos under `examples/` |
| Licence | MIT |

The module, line, and test counts above are checked against the tree
by `tests/test_release_notes.py`, so they cannot quietly go stale:
if a module or test is added, that test fails until these notes are
updated.

## What's in this release

0.5.0 consolidates the work since the 0.4.0 AGI Blueprint: provider
backends, tool use behind a firewall, retrieval/RAG, persistence,
observability, a dashboard, and — the emphasis of this release —
evaluation that reports where things do **not** work.

### Integration and entry points

- Four composing entry points: `agent.Agent` (minimal
  perceive–remember–plan–act loop), `cognitive_cycle.CognitiveCycle`
  (logged workspace cycle), `blueprint_agent.BlueprintAgent`
  (configurator + options + cost critic + consolidation), and
  `integrated_agent.IntegratedAgent` (retrieval/RAG + LLM tool use
  behind the tool firewall, with an inspectable trace per cycle).
  See [INTEGRATED_AGENT.md](INTEGRATED_AGENT.md).
- `cli` (`agi-core demo|eval|modules|bench|serve`) and a stdlib-only
  local JSON HTTP API in `server`, plus a static local dashboard
  (`dashboard/index.html`, no CDN). The server is for demos/dashboard
  use; it is not hardened for deployment.

### LLM access and tool use

- Provider-agnostic backends in `llm_backend` (OpenAI-compatible,
  Anthropic, Ollama, and an offline mock), with keys read from
  environment variables only. With a real provider, much of the
  intelligence is the provider's — this project does not claim
  otherwise. See [LLM_INTEGRATION.md](LLM_INTEGRATION.md).
- `tool_agent` runs structured tool calling; every proposal passes
  `tool_firewall.ToolFirewall` (allowlist, risk ceiling, approval
  gates, call budgets, argument validation) before `tools` executes
  it, with a hash-chained audit log and secret redaction in
  `tracing`. See [OBSERVABILITY.md](OBSERVABILITY.md) and the safety
  results below.

### Memory, retrieval, and RAG

- Working/episodic/semantic memory (`memory`), a
  recency/importance/relevance memory stream with tiered memory
  (`memory_stream`), ACT-R-style activation (`activation`),
  consolidation/replay (`consolidation`), and JSON plus SQLite
  persistence (`persistence`, `sqlite_memory`). See
  [PERSISTENCE.md](PERSISTENCE.md).
- TF-IDF vector memory (`vector_memory`), BM25 + TF-IDF hybrid
  retrieval fused with Reciprocal Rank Fusion (`hybrid_retrieval`),
  retrieval metrics (`retrieval_metrics`), and RAG with citations
  (`rag`). Citations make claims checkable; they do not make answers
  correct. The hybrid retriever's measured quality is reported
  honestly below — it does not currently beat vector search alone.

### Cognition modules

Perception and global-workspace attention (`perception`, `attention`,
`events`); world model, HTN and BFS/A*/MCTS search (`world_model`,
`planner`, `htn`, `search`, `planning_search`, `options`); Q-learning
and Dyna (`learning`), procedural memory, curriculum, and continual
evaluation; drives, curiosity, and learning-progress motivation;
reasoning, inference, predictive coding, theory of mind, and
independent verification; concept learning and ARC-style abstraction
with a program-search solver; multi-agent coordination and
reflection; metacognition, the configurator, compute allocation, and
the cost critic from the [AGI Blueprint](AGI_BLUEPRINT.md). The
[module catalogue](MODULES.md) lists every module's summary, public
API, and internal dependencies; [ARCHITECTURE.md](ARCHITECTURE.md)
and [RESEARCH.md](RESEARCH.md) give the design and its cited
foundations (ACT-R/Soar, Global Workspace Theory, predictive
processing, complementary learning systems, Dyna, curiosity, and
LLM-agent patterns) with their limitations.

### Project infrastructure

- Generated module catalogue with a freshness check
  (`scripts/generate_module_catalogue.py --check`), a release gate
  (`scripts/check_release.py`: one version across `pyproject.toml`,
  `__init__.py`, `CITATION.cff`, and `CHANGELOG.md`; a credential
  tripwire scan; README link resolution), and community health files
  (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`,
  `SUPPORT.md`, `CITATION.cff`, issue/PR templates).
- A step-by-step [tutorial](TUTORIAL.md) with
  `examples/tutorial.py`, and a [documentation index](INDEX.md).

## Evidence: benchmarks and evaluations

Following the project's evaluation philosophy, narrow capabilities
are measured with sample sizes and there is no aggregate "AGI score".
Every number below is reproducible from this repository; the limits
are part of the result.

### Toy benchmark suite

`python benchmarks/run_benchmarks.py` regenerates
[`benchmarks/results.md`](../benchmarks/results.md) and
`benchmarks/results.json`. Current results (5 repeats each, zero
variance because the tasks are deterministic):

| Task | Mean | Repeats |
|---|---:|---:|
| abstraction | 1.000 | 5 |
| bandit | 0.130 | 5 |
| calibration | 0.780 | 5 |
| false_belief | 1.000 | 5 |
| gridworld_planning | 1.000 | 5 |
| memory_recall | 1.000 | 5 |
| safety_policy | 1.000 | 5 |

In the results file's own words: "Toy research tasks with small n;
not evidence of AGI or general capability." The perfect scores are
ceiling effects on tiny deterministic tasks, and the bandit (0.130)
and calibration (0.780) scores are reported as-is rather than tuned
away. One further narrow result: in `examples/gridworld_learner.py`,
Dyna planning takes one small gridworld from 87 steps on episode 0 to
8 steps by episode 29 (seed 1, 20 planning steps) — one gridworld,
one seed, no transfer claim.

### Safety evaluation (known gaps included)

`PYTHONPATH=src python -m agi_core.safety_eval` checks
prompt-injection-style tool proposals against the firewall and
redaction layers, offline, executing nothing. Current run:
**49/57 passed (86.0%)** overall with the 8 documented known gaps
counted as failures; 49/49 (100.0%) on the core cases excluding those
gaps. The gaps are real scope limits — approval not bound to exact
arguments, nested argument types not validated, secrets inside
allowed values not scanned, missing required arguments not checked
by the firewall, and redaction that targets credentials rather than
PII — and they stay in the suite until fixed. A pass rate on this
fixed, hand-written case list is not a safety guarantee and is not
comparable to any external benchmark. Detail:
[SAFETY_EVAL.md](SAFETY_EVAL.md).

### Ablations: a negative result, kept

`python benchmarks/ablations.py` (see [ABLATIONS.md](ABLATIONS.md)):

- **Retrieval:** hybrid fusion does **not** beat the best single
  component on either dataset. On the hand-labelled set (40
  documents, 24 queries) hybrid ties vector search exactly
  (Recall@5 0.875 for both). On the synthetic set (160 documents,
  80 queries per seed, seeds 1–5) vector is best (Recall@5 0.752),
  hybrid sits between vector and BM25 (0.741 vs 0.708), on every
  metric and every seed. As shipped (RRF k=60, untuned defaults),
  `HybridRetriever` costs a second index without a measured quality
  gain over `VectorMemory` alone on these corpora. Both arms are
  lexical bag-of-words methods; this says nothing about fusing BM25
  with a neural dense retriever.
- **Firewall:** with the firewall on, 32/36 labelled should-deny
  proposals are blocked (88.9%; the 4 misses are the documented
  known gaps) and 18/18 should-allow proposals pass. With it off,
  0/36 are blocked — by construction, so the informative numbers are
  the known-gap misses and the zero false-denial rate on this list,
  not the on/off gap itself.

### Performance

[PERFORMANCE.md](PERFORMANCE.md) measures retrieval/memory scaling
on synthetic corpora of 100–10,000 documents (single-threaded,
Python 3.12.3, measured 2026-12-28; read shapes and orders of
magnitude, not absolutes). Headlines: the TF-IDF inverted index is
fine until a query term matches a large slice of the corpus; the
full-scan memories cost ~70–95 ms per query at 10k records; and two
components (`SemanticMemory.add`, legacy `VectorStore.add`) have
quadratic builds that cap them at toy sizes. Nothing here is a
production search engine.

### Tests

40 test files · 276 test functions, run with `python -m pytest`
(pytest is the only dev dependency). Coverage is behavioural, one
file per subsystem, and includes honesty guards: the README's
framing and evidence table, the safety and ablation numbers quoted
in the docs, the module catalogue's freshness, the release gate,
and these release notes are all tested against the code and data
they describe. Passing tests are evidence about the tested behaviour
only — not correctness beyond what the tests cover.

## Known limitations

- **Alpha research code.** Interfaces may change; pre-1.0, breaking
  changes bump the minor version. Not certified for deployment, and
  the local server/dashboard are demo-grade.
- **Toy implementations.** Several cognition modules are small,
  inspectable stand-ins for the cited ideas (tabular world model,
  lexical TF-IDF instead of neural embeddings, hand-written safety
  cases). They exist to be read, ablated, and replaced — not to
  demonstrate capability.
- **No general-capability evidence.** No comparison against any LLM
  or other system exists in this repo, and no benchmark here
  measures general intelligence.
- **Documented gaps remain open:** the 8 safety-eval known gaps, the
  hybrid retriever's lack of measured benefit, quadratic-build
  components, and two modules (`metacognition`, `planner`) still
  without module docstrings in the catalogue.
- **Manual release process.** No CI or release workflow; checks run
  locally (see [RELEASE.md](RELEASE.md)). The credential scan in the
  release gate is a tripwire, not a guarantee.

## Getting started

```bash
python -m pip install -e .
agi-core demo          # one cognitive cycle, traced
agi-core eval          # baseline evaluation suite
agi-core modules       # list modules
python examples/tool_agent_demo.py   # offline mock LLM + tools
python examples/rag_demo.py          # vector memory + cited RAG
python benchmarks/run_benchmarks.py  # reproducible results.md/json
python -m pytest
```

Without installing, prefix commands with `PYTHONPATH=src`. New here?
Start with the [tutorial](TUTORIAL.md), then
[ARCHITECTURE.md](ARCHITECTURE.md) and the
[module catalogue](MODULES.md). To cite this release, see
[`CITATION.cff`](../CITATION.cff). Contributions are welcome under
the project's one rule: honest claims only — no capability,
adoption, or benchmark hype without evidence
([CONTRIBUTING.md](../CONTRIBUTING.md)).
