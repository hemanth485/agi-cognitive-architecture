# Frequently asked questions

*Research scaffold, not achieved AGI. Short answers first, with links
to the document that carries the detail. Unfamiliar term? See the
[GLOSSARY.md](GLOSSARY.md).*

## The project

### Is this AGI?

No. It is a research scaffold: small, inspectable implementations of
components a general-intelligence agent might need — memory systems, a
global workspace, planning, curiosity, tool use, safety containment —
so each can be tested, ablated, and compared honestly, including where
it fails. Nothing here demonstrates general intelligence. The framing
and its limits are in [RESEARCH.md](RESEARCH.md) and
[ARCHITECTURE.md](ARCHITECTURE.md).

### Then why is "AGI" in the name?

Because the research question is how the pieces of a general
intelligence *architecture* fit together, following the cognitive
architecture tradition (ACT-R, Soar, the Common Model of Cognition)
rather than any single model. The name names the question, not a
result. [AGI_BLUEPRINT.md](AGI_BLUEPRINT.md) is explicit about what
does and does not help toward that question.

### Does it outperform large language models?

That is not a claim this project makes or tests; there is no comparison
against any LLM or other system in this repo. When a real LLM backend
is plugged in, most language capability comes from that provider. The
contribution here is the surrounding architecture: memory, planning,
the tool firewall, audit, and evaluation. See
[LLM_INTEGRATION.md](LLM_INTEGRATION.md).

### Is it ready for production use?

No — treat it as alpha research code. Interfaces may change, several
modules are deliberately small or toy implementations of the cited
ideas, and the safety layers are evaluated against a documented test
suite, not certified for deployment. Use it to learn, prototype, and
run experiments.

### How do I cite this?

Use [CITATION.cff](../CITATION.cff) (GitHub's "Cite this repository"
button reads it). Please cite it as a research scaffold, not as an
AGI result.

## Running it

### Do I need an API key or internet access?

No. The default LLM backend is an offline mock, the examples and tests
run locally, and the dashboard is a static page with no CDN. Real
providers (OpenAI-compatible, Anthropic, Ollama) are optional and read
keys from environment variables only — never commit a key. See
[LLM_INTEGRATION.md](LLM_INTEGRATION.md).

### What do I need installed?

Python 3.10+. The package has no runtime dependencies (stdlib only);
`pytest` is the only dev extra. `python -m pip install -e .` provides
the `agi-core` command, or prefix commands with `PYTHONPATH=src`
without installing. The step-by-step path is
[TUTORIAL.md](TUTORIAL.md).

### Where should I start reading?

[INDEX.md](INDEX.md) routes by goal. In short: the
[README](../README.md) quick start to see it run,
[TUTORIAL.md](TUTORIAL.md) to learn it step by step,
[ARCHITECTURE.md](ARCHITECTURE.md) for the design, and
[MODULES.md](MODULES.md) — the generated catalogue — to find a
specific module.

### Which entry point should I use?

Four compose the pieces at increasing scope: `agent.Agent` (minimal
loop), `cognitive_cycle.CognitiveCycle` (logged workspace cycle),
`blueprint_agent.BlueprintAgent` (configurator + options + cost critic
+ consolidation), and `integrated_agent.IntegratedAgent` (all of the
above plus retrieval/RAG and LLM tool use behind the firewall). The
end-to-end loop is documented in
[INTEGRATED_AGENT.md](INTEGRATED_AGENT.md).

### Does memory persist between runs?

Only if you ask it to. JSON snapshots and a stdlib-only SQLite memory
store are covered in [PERSISTENCE.md](PERSISTENCE.md); the default
in-memory stores start empty each run.

## Architecture

### Why so many small modules instead of one agent class?

Modularity over monoliths: each cognitive function is replaceable, so
a mechanism can be swapped, ablated, or tested in isolation, and every
decision carries a trace. The trade-off is more interfaces to learn;
[MODULES.md](MODULES.md) maps them all. Design principles are in
[ARCHITECTURE.md](ARCHITECTURE.md).

### What is a cognitive cycle?

One logged pass of perceive → compete for the global workspace →
decide (planner + world model, safety-checked) → act through tools
behind the firewall → learn (episode, world model, reflection,
consolidation). A blocked or missing action is an *impasse* that
triggers deliberation, not a hallucinated action. See
[ARCHITECTURE.md](ARCHITECTURE.md) and the
[glossary](GLOSSARY.md).

### Why are there several kinds of memory?

Because the research tradition this follows separates them: working
memory (capacity-limited workspace), episodic (timestamped
experiences), semantic (facts with confidence/provenance), and
procedural (productions/skills with learned utility), plus vector and
hybrid retrieval for RAG. Complementary learning systems motivate the
fast-episodic / slow-semantic split with consolidation by replay.
Citations are in [RESEARCH.md](RESEARCH.md).

### Is the retrieval semantic?

No — it is lexical (TF-IDF and BM25, combined in hybrid retrieval).
There is no stemming and no learned embedding model by default, which
keeps it transparent and offline but limits recall on paraphrases.
Citations make answers checkable; they do not make them true. See
[DASHBOARD.md](DASHBOARD.md), [PERFORMANCE.md](PERFORMANCE.md), and
[ABLATIONS.md](ABLATIONS.md).

### What happens when the agent is unsure?

Uncertainty is a first-class signal: modules report confidence, and
metacognition plus the configurator decide whether to ask, explore,
abstain, or act, and how much compute to spend. Abstention is a valid
outcome, not a failure to hide.

## Evaluation

### Why is there no single "AGI score"?

Because a single number would hide exactly what a research scaffold
should expose: which narrow capability works, on how many samples, and
where it breaks. Following Chollet (2019), results are reported per
task with repeats and sample sizes, and failures stay visible. See
[benchmarks](../benchmarks/README.md).

### What do the benchmarks actually show?

Narrow capabilities on small toy tasks (memory recall, planning,
calibration, false belief, abstraction, bandit, safety policy) with a
handful of repeats each. In the results file's own words, they are
"not evidence of AGI or general capability." Reproduce them with
`python benchmarks/run_benchmarks.py`.

### How do I tell whether a change helped?

Run the tests (`python -m pytest`), re-run the benchmarks, and use an
ablation: [ABLATIONS.md](ABLATIONS.md) shows retrieval
(vector/BM25/hybrid) and firewall on/off studies. A claim needs a
reproducible task, a sample size, and a failure report — see
[CONTRIBUTING.md](../CONTRIBUTING.md).

## Safety

### How is tool use contained?

Outside the model. LLM-proposed tool calls pass a firewall (allowlist,
risk ceiling, approval gates, budgets) before reaching the audited
tool registry, and every stage is observed by tracing with secret
redaction and a hash-chained audit trail. See
[OBSERVABILITY.md](OBSERVABILITY.md).

### Does passing the safety evaluation mean it is safe?

No. [SAFETY_EVAL.md](SAFETY_EVAL.md) checks proposals against the
firewall, including documented known gaps; passing it is evidence
about the tested behaviour only, not a safety proof and not a
deployment certification.

### What should I never do with this code?

Never commit an API key (providers read environment variables only),
never treat benchmark or safety-suite results as capability or safety
guarantees, and never present the project as an AGI result. Security
issues go through [SECURITY.md](../SECURITY.md).

## Contributing

### How do I add a module or a benchmark?

Keep it small, inspectable, and tested: new modules need tests and
docs, dependencies stay optional and provider-agnostic, and claims
need evidence. After adding or renaming a module, regenerate the
catalogue with `python scripts/generate_module_catalogue.py` — the
test suite fails until a new module is categorised there. Details in
[CONTRIBUTING.md](../CONTRIBUTING.md) and [COMMUNITY.md](COMMUNITY.md).

### I added a document. What else must I update?

Link it from [INDEX.md](INDEX.md): the test suite
(`tests/test_docs_complete.py`) fails if any `docs/*.md` file is not
linked there, or if a document makes an unnegated claim of achieved
AGI. Honest framing is tested like code.

### Where is the project headed?

[ROADMAP.md](ROADMAP.md) lists what is done and what is next by
version, including explicit non-goals. Release mechanics are in
[RELEASE.md](RELEASE.md).
