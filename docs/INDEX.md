# Documentation index

Start here. This project is an open-source **research scaffold** for
modular, inspectable general-intelligence agents — not a claim of
achieved AGI. Everything runs offline with no API key by default
(mock LLM backend); see [RESEARCH.md](RESEARCH.md) for cited
foundations and honest limitations.

## Pick a path

| You want to… | Read / run |
|---|---|
| See it work in a minute | [README](../README.md) quick start, then `agi-core demo` |
| Learn it step by step | [TUTORIAL.md](TUTORIAL.md) + `examples/tutorial.py` (notebook-style, offline) |
| Understand the design | [ARCHITECTURE.md](ARCHITECTURE.md), then [AGI_BLUEPRINT.md](AGI_BLUEPRINT.md) |
| Find a specific module | [MODULES.md](MODULES.md) — generated catalogue of all `src/agi_core/` modules |
| Run the end-to-end agent | [INTEGRATED_AGENT.md](INTEGRATED_AGENT.md) + `examples/integrated_demo.py` |
| Plug in a real LLM | [LLM_INTEGRATION.md](LLM_INTEGRATION.md) |
| Persist memory across runs | [PERSISTENCE.md](PERSISTENCE.md) + `examples/persistence_demo.py` |
| Inspect traces / audit | [OBSERVABILITY.md](OBSERVABILITY.md), [DASHBOARD.md](DASHBOARD.md) |
| Check the evidence | [RESEARCH.md](RESEARCH.md), [benchmarks](../benchmarks/README.md), [ROADMAP.md](ROADMAP.md) |
| Get a short answer | [FAQ.md](FAQ.md) — is this AGI, API keys, production use, safety, citing |
| Decode a term | [GLOSSARY.md](GLOSSARY.md) — every architecture term as used in this repo |
| Contribute | [CONTRIBUTING.md](../CONTRIBUTING.md), [COMMUNITY.md](COMMUNITY.md) |

## Architecture at a glance

One cognitive cycle: perceive → compete for the workspace → decide
(planner + world model, safety-checked; a blocked or missing action is
an impasse, not a hallucinated action) → act through tools behind a
firewall → learn (episode, world model, reflection, consolidation).
Full detail in [ARCHITECTURE.md](ARCHITECTURE.md) and
[INTEGRATED_AGENT.md](INTEGRATED_AGENT.md).

```mermaid
flowchart TD
    ENV["Environment / user"] --> PER["Perception<br/>perception"]
    PER --> WS["Attention & global workspace<br/>attention · events · memory.WorkingMemory"]
    subgraph MEM["Memory systems"]
        EP["Episodic<br/>memory · memory_stream · sqlite_memory"]
        SEM["Semantic<br/>memory · concepts"]
        PROC["Procedural<br/>procedural · options"]
        VEC["Vector / hybrid retrieval + RAG<br/>vector_memory · hybrid_retrieval · rag"]
    end
    WS <--> MEM
    WS --> PLAN["Planner + world model<br/>planner · htn · search · world_model · cost_critic"]
    PLAN --> SAFE{"Safety layer<br/>safety"}
    SAFE -->|"impasse: blocked / no candidate"| WS
    SAFE -->|"approved action"| FW["Tool firewall<br/>tool_firewall"]
    LLM["LLM backend (mock by default)<br/>llm_backend · tool_agent"] -->|"requests tool calls"| FW
    FW --> TOOLS["Tool registry (audited)<br/>tools"]
    TOOLS --> ENV
    TOOLS --> LEARN["Learn & reflect<br/>learning · consolidation · reflection · curiosity"]
    LEARN --> MEM
    LEARN --> PLAN
    META["Metacognition & configurator<br/>metacognition · configurator · compute_allocation"] -.->|"mode, compute budget, abstain/ask"| WS
    META -.-> PLAN
    TRACE["Tracing & hash-chained audit<br/>tracing"] -.-> WS
    TRACE -.-> TOOLS
    EVAL["Evaluation (narrow tasks, no AGI score)<br/>evaluation · benchmarks"] -.-> LEARN
```

The same loop in plain text (for terminals and diffs):

```
Environment -> Perception -> Attention/Workspace -> Planner -> Safety -> Tool firewall -> Tools -> Environment
                                  ^   |                 ^            | impasse
                                  |   v                 |            v
                             Memory systems        World model   deliberation
                             (episodic / semantic / procedural / vector+RAG)
                                  ^                                   |
                                  +---- Learn / reflect / consolidate-+
        Metacognition + configurator set mode & compute budget throughout;
        tracing + hash-chained audit observe every stage; evaluation scores
        narrow capabilities with sample sizes (no aggregate "AGI score").
```

Entry points that compose these pieces: `agent.Agent` (minimal loop),
`cognitive_cycle.CognitiveCycle` (logged workspace cycle),
`blueprint_agent.BlueprintAgent` (configurator + options + cost critic
+ consolidation), and `integrated_agent.IntegratedAgent` (all of the
above + retrieval/RAG + LLM tool use behind the firewall). See the
[module catalogue](MODULES.md) for every module's summary, public API
and internal dependencies.

## All documents

| Document | What it covers |
|---|---|
| [README](../README.md) | Overview, quick start, module areas, evaluation philosophy |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Design principles, the cognitive cycle, memory systems, safety, limitations |
| [AGI_BLUEPRINT.md](AGI_BLUEPRINT.md) | Original design synthesis: configurator/executive, options, consolidation/replay, cost critic, generalisation evaluation |
| [MODULES.md](MODULES.md) | **Generated** catalogue of every `src/agi_core/` module: summary, public API, internal dependencies, size |
| [TUTORIAL.md](TUTORIAL.md) | Notebook-style walkthrough: install, agent, RAG, tools + firewall, benchmarks, dashboard, honest limits (`examples/tutorial.py`) |
| [INTEGRATED_AGENT.md](INTEGRATED_AGENT.md) | The end-to-end traceable loop: retrieve → plan → tool + firewall → learn, result/evaluation/audit |
| [LLM_INTEGRATION.md](LLM_INTEGRATION.md) | Provider-agnostic LLM access with structured tool calling (mock by default, key-free) |
| [PERSISTENCE.md](PERSISTENCE.md) | JSON snapshots and the SQLite memory store (stdlib-only) |
| [OBSERVABILITY.md](OBSERVABILITY.md) | Tracing spans, secret redaction, hash-chained audit trail |
| [DASHBOARD.md](DASHBOARD.md) | Static local dashboard, vector memory and RAG |
| [RESEARCH.md](RESEARCH.md) | Cited foundations (ACT-R/Soar, Global Workspace, predictive processing, CLS, Dyna, curiosity, LLM-agent patterns) and limitations |
| [FAQ.md](FAQ.md) | Short honest answers: is this AGI, LLM comparison, API keys, production use, benchmarks, safety, citing, contributing |
| [GLOSSARY.md](GLOSSARY.md) | Architecture terms (workspace, impasse, consolidation, firewall, RAG, …) as used here, each linked to its module/doc |
| [ABLATIONS.md](ABLATIONS.md) | Retrieval (vector/BM25/hybrid) and firewall on/off ablation studies |
| [PERFORMANCE.md](PERFORMANCE.md) | Retrieval scaling/latency checks |
| [SAFETY_EVAL.md](SAFETY_EVAL.md) | Prompt-injection/tool-firewall evaluation, including known gaps |
| [ROADMAP.md](ROADMAP.md) | What is done, what is next, by version |
| [RELEASE.md](RELEASE.md) | Release checklist and version consistency |
| [AUDIT.md](AUDIT.md) | Final audit gate: examples and benchmarks run, dashboard files exist, no secrets (`scripts/final_audit.py`) |
| [RELEASE_NOTES_0.5.0.md](RELEASE_NOTES_0.5.0.md) | 0.5.0 release notes: what shipped, evidence, known limits |
| [COMMUNITY.md](COMMUNITY.md) | Issues, proposals and benchmark-result contributions |
| [INDEX.md](INDEX.md) | This index: reading paths, architecture at a glance, repository map |
| [Examples](../examples/README.md) | Runnable offline demos (`PYTHONPATH=src python examples/<name>.py`) |
| [Benchmarks](../benchmarks/README.md) | Reproducible narrow benchmarks and results |
| [CHANGELOG.md](../CHANGELOG.md) | Release history |
| [CONTRIBUTING.md](../CONTRIBUTING.md) · [SUPPORT.md](../SUPPORT.md) · [SECURITY.md](../SECURITY.md) · [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md) | Contributing, getting help, security policy, community standards |

## Repository map

```
src/agi_core/    the package (see MODULES.md)
examples/        offline runnable demos, one per subsystem
benchmarks/      reproducible benchmark runner + results.md/json
dashboard/       static local dashboard (no CDN) + data generator
docs/            this index and the guides above
scripts/         maintenance generators (module catalogue)
tests/           pytest suite (python -m pytest)
```

## Keeping the catalogue fresh

`docs/MODULES.md` is generated from `src/agi_core/` — never edit it by
hand. After adding, renaming or re-documenting a module:

```bash
python3 scripts/generate_module_catalogue.py           # regenerate
python3 scripts/generate_module_catalogue.py --check   # verify (CI-friendly)
```

A brand-new module appears under "Other / uncategorised" and the test
suite fails until it is placed in `CATEGORIES` in the generator, so
the catalogue cannot silently drift from the source. Likewise,
`tests/test_docs_complete.py` fails if any `docs/*.md` file is not
linked from this index, so a new document cannot silently go
undiscoverable — add its row above when you add the file.
