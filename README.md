# AGI Cognitive Architecture

An open-source research framework for building modular, inspectable
general-intelligence agents — in plain Python, offline by default, with
no API key required.

> **Honest framing:** this is a research scaffold, not a claim of
> achieved AGI. It provides clean interfaces for perception, attention,
> memory, world modelling, planning, reasoning, learning, curiosity,
> tool use, multi-agent coordination, evaluation, and safety so
> experiments can be compared honestly — including where they fail.
> See [docs/RESEARCH.md](docs/RESEARCH.md) for cited foundations and
> honest limitations, and the [evidence table](#evidence) below for
> exactly what is (and is not) demonstrated.

## Start here

| You want to… | Go to |
|---|---|
| See it run in a minute | [Quick start](#quick-start), then `agi-core demo` |
| Learn it step by step | [docs/TUTORIAL.md](docs/TUTORIAL.md) + `examples/tutorial.py` |
| Understand the design | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), then [docs/AGI_BLUEPRINT.md](docs/AGI_BLUEPRINT.md) |
| Find a specific module | [docs/MODULES.md](docs/MODULES.md) — generated catalogue of every module |
| Check the evidence | [Evidence](#evidence) below, [benchmarks](benchmarks/README.md), [docs/RESEARCH.md](docs/RESEARCH.md) |
| Contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |

Full map: [docs/INDEX.md](docs/INDEX.md).

## Architecture

```
Perception -> Attention/Workspace -> Planner -> Reasoner -> Tools
     ^              |                    |           |          |
     |              v                    v           v          v
  Environment   Episodic Memory     World Model   Safety    Audit log
                    Semantic Memory  Procedural    Policy
                         \__ Learning / Reflection / Evaluation __/
```

Design sources: Common Model of Cognition (ACT-R/Soar), Global
Workspace Theory, predictive processing/active inference,
complementary learning systems, model-based RL (Dyna), curiosity
(Pathak et al.), and LLM-agent patterns (ReAct, Reflexion, Voyager,
CoALA). Full citations in [docs/RESEARCH.md](docs/RESEARCH.md).

Entry points that compose the pieces: `agent.Agent` (minimal loop),
`cognitive_cycle.CognitiveCycle` (logged workspace cycle),
`blueprint_agent.BlueprintAgent` (configurator + options + cost critic
+ consolidation), and `integrated_agent.IntegratedAgent` (retrieval/RAG
+ LLM tool use behind the tool firewall). See
[docs/INTEGRATED_AGENT.md](docs/INTEGRATED_AGENT.md).

## Quick start

Requires Python 3.10+. No API key is needed: the default LLM backend
is an offline mock.

```bash
python -m pip install -e .
agi-core demo          # one cognitive cycle, traced
agi-core eval          # baseline evaluation suite
agi-core modules       # list modules
python examples/gridworld_learner.py   # Dyna agent: 87 -> 8 steps
python examples/tool_agent_demo.py   # offline mock LLM + tools
python examples/rag_demo.py          # vector memory + cited RAG
python benchmarks/run_benchmarks.py  # reproducible results.md/json
python -m pytest
```

Without installing, prefix commands with `PYTHONPATH=src` (for example
`PYTHONPATH=src python examples/rag_demo.py`).

Dashboard: open `dashboard/index.html` locally (static, no CDN).
LLM providers are optional and key-free by default (mock backend);
real providers read keys from environment variables only — see
[docs/LLM_INTEGRATION.md](docs/LLM_INTEGRATION.md).

## Evidence

Every claim below points at something you can inspect or re-run, and
states its limit in the same row. If a claim is not in this table, we
are not making it.

| Claim | Evidence in this repo | Reproduce it | What it does **not** show |
|---|---|---|---|
| A modular, inspectable architecture exists as code, not just prose | 60+ small modules in `src/agi_core/`, catalogued with public APIs and internal dependencies in [docs/MODULES.md](docs/MODULES.md) | `agi-core modules` | That the modules add up to general intelligence; several are deliberately small/toy implementations of the cited ideas |
| It runs offline with no API key by default | Mock LLM backend; examples need no network or secrets ([docs/LLM_INTEGRATION.md](docs/LLM_INTEGRATION.md)) | `python examples/tool_agent_demo.py` | Anything about real LLM quality — with a real provider, the intelligence is largely the provider's |
| Narrow capabilities are measured, with sample sizes | [benchmarks/results.md](benchmarks/results.md): 7 toy tasks (memory recall, planning, calibration, false belief, abstraction, bandit, safety policy), 5 repeats each | `python benchmarks/run_benchmarks.py` | General capability. In the results file's own words: "Toy research tasks with small n; not evidence of AGI or general capability." |
| Model-based planning (Dyna) helps on a toy gridworld | `examples/gridworld_learner.py`: 87 steps on episode 0 → 8 steps by episode 29 (seed 1, 20 planning steps) | `python examples/gridworld_learner.py` | Transfer to other environments, seeds, or real-world tasks; it is one small gridworld |
| Tool use is contained outside the model | Tool firewall (allowlist, risk ceiling, approval gates, budgets), hash-chained audit, secret redaction; measured in [docs/SAFETY_EVAL.md](docs/SAFETY_EVAL.md), including documented known gaps | `PYTHONPATH=src python -m agi_core.safety_eval` | That the system is safe in deployment. The suite checks proposals against the firewall; passing it is not a safety proof |
| Retrieval answers carry citations | TF-IDF vector memory + hybrid retrieval + RAG in `vector_memory`, `hybrid_retrieval`, `rag` | `python examples/rag_demo.py` | That answers are correct — citations make claims checkable, they do not make them true |
| Behaviour is pinned down by tests | Pytest suite in `tests/`, one file per subsystem, including honesty guards on docs and safety reporting | `python -m pytest` | Correctness beyond what the tests cover; passing tests are evidence about the tested behaviour only |

## Modules (`src/agi_core/`)

The generated [module catalogue](docs/MODULES.md) is authoritative;
this is the map by area.

| Area | Modules |
|---|---|
| Perception & attention | `perception`, `attention`, `events` |
| Memory | `memory`, `memory_stream`, `activation`, `embeddings`, `persistence`, `sqlite_memory` |
| Retrieval & RAG | `vector_memory`, `hybrid_retrieval`, `rag`, `retrieval_metrics` |
| World & planning | `world_model`, `planner`, `htn`, `search` (BFS/A*/MCTS), `planning_search`, `options` |
| Learning | `learning` (Q/Dyna/consolidation), `procedural`, `curriculum`, `consolidation`, `continual_eval` |
| Motivation | `drives`, `curiosity`, `learning_progress`, `goal_management`, `uncertainty` |
| Reasoning | `reasoner`, `inference`, `predictive`, `theory_of_mind`, `verification` |
| Language & LLM | `language`, `llm`, `llm_backend` (provider interface + mock), `tool_agent` |
| Action & safety | `tools` (registry + audit), `tool_firewall`, `safety` (policy engine), `safety_eval` |
| Social | `multi_agent`, `reflection` |
| Integration | `agent`, `cognitive_cycle`, `blueprint_agent`, `integrated_agent`, `configurator`, `config`, `cli`, `server` |
| Observability | `tracing` (spans, redaction, hash-chained audit), `trajectory` |
| Evaluation | `evaluation`, `benchmarks`, `environments`, `metacognition`, `generalization` |

## Evaluation philosophy

Following Chollet (2019), we measure narrow capabilities with sample
sizes (memory recall, planning solve rate, calibration) and compute
**no aggregate "AGI score"**. Report where it fails: known gaps are
documented as gaps (see [docs/SAFETY_EVAL.md](docs/SAFETY_EVAL.md)),
not averaged away. Roadmap and non-goals are in
[docs/ROADMAP.md](docs/ROADMAP.md).

## AGI Blueprint

[docs/AGI_BLUEPRINT.md](docs/AGI_BLUEPRINT.md) is the original design
synthesis: configurator/executive, options, consolidation/replay, cost
critic, and generalisation evaluation — with honest limits on what
helps toward AGI vs hype. Run `python examples/blueprint_demo.py`.

## FAQ

### Is this AGI?

No. It is a research scaffold for experimenting with the *components*
a general-intelligence agent might need — memory systems, a global
workspace, planning, curiosity, tool use, safety containment — each
implemented small enough to inspect, ablate, and test. Nothing here
demonstrates general intelligence, and the benchmark results say so
explicitly.

### Does it outperform large language models?

That is not a claim this project makes or tests. There is no
comparison against any LLM or other system in this repo. When a real
LLM backend is plugged in, most language capability comes from that
provider; the contribution here is the surrounding architecture
(memory, planning, firewall, audit, evaluation).

### Do I need an API key or internet access?

No. The default backend is an offline mock, the examples and tests run
locally, and the dashboard is a static page with no CDN. Real
providers (OpenAI-compatible, Anthropic, Ollama) are optional and read
keys from environment variables only — never commit a key. See
[docs/LLM_INTEGRATION.md](docs/LLM_INTEGRATION.md).

### Why is there no single "AGI score"?

Because a single number would hide exactly what a research scaffold
should expose: which narrow capability works, on how many samples, and
where it breaks. Following Chollet (2019), results are reported per
task with repeats, and failures stay visible.

### Is it ready for production use?

No — treat it as alpha research code (that is also its PyPI
classifier). Interfaces may change, several modules are toy
implementations, and the safety layers are evaluated against a
documented test suite, not certified for deployment. Use it to learn,
prototype, and run experiments.

### How do I add a module or a benchmark?

Keep it small, inspectable, and tested: new modules need tests and
docs, dependencies stay optional and provider-agnostic, and claims
need evidence (a reproducible task, a sample size, a failure report).
After adding or renaming a module, regenerate the catalogue with
`python scripts/generate_module_catalogue.py`. Details in
[CONTRIBUTING.md](CONTRIBUTING.md).

### How do I cite this?

Use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository"
button reads it). Please cite it as a research scaffold, not as an
AGI result.

## Contributing

Small, focused pull requests with a clear research rationale are
welcome. Honest claims only: no capability, adoption, or benchmark
hype without evidence. See [CONTRIBUTING.md](CONTRIBUTING.md),
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SUPPORT.md](SUPPORT.md),
and [SECURITY.md](SECURITY.md).

## License

MIT — see [LICENSE](LICENSE).
