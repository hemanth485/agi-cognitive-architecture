# Tutorial: a notebook-style walkthrough

Work through this page top to bottom, running each cell as you go.
Every chapter also exists as a function in
[`examples/tutorial.py`](../examples/tutorial.py), so you can either
paste the cells into a notebook / REPL, or run the whole walkthrough
at once:

```bash
PYTHONPATH=src python examples/tutorial.py              # all chapters
PYTHONPATH=src python examples/tutorial.py --json       # machine-readable
PYTHONPATH=src python examples/tutorial.py --chapter rag  # one chapter
```

Everything here runs **offline, with no API key**, and writes no
files. Expected outputs below are real (trimmed); exact float scores
may shift if you edit the example corpus, which is itself a lesson in
chapter 2.

> **Honest framing before we start.** This is a research scaffold for
> modular, inspectable general-intelligence agents —
> **not achieved AGI**, and nothing in this tutorial is evidence of general
> capability. Retrieval is lexical, the default language-model
> backend is a deterministic mock, and the benchmarks are small toy
> probes. The point is that every piece is inspectable: you can see
> *why* it answered, *what* it refused, and *where* it fails. Cited
> foundations and limitations: [RESEARCH.md](RESEARCH.md).

| Chapter | You will… | Run it |
|---|---|---|
| 0 | install and verify | `agi-core demo` |
| 1 | drive the minimal agent loop | `--chapter agent` |
| 2 | search memory, get cited answers, watch abstention | `--chapter rag` |
| 3 | put tools behind the firewall | `--chapter tools` |
| 4 | read benchmarks without fooling yourself | `--chapter benchmarks` |
| 5 | open and refresh the dashboard | `--chapter dashboard` |
| 6 | run the integrated capstone | `--chapter integrated` |

---

## Chapter 0 — Install

Requires Python ≥ 3.10. The package has **no runtime dependencies**
(stdlib only); `pytest` is the only dev extra.

```bash
git clone https://github.com/hemanth485/agi-cognitive-architecture
cd agi-cognitive-architecture
python -m pip install -e .        # editable install; provides agi-core
agi-core demo                     # one cognitive cycle, traced (JSON)
agi-core modules                  # list every module in src/agi_core/
python -m pytest                  # the test suite
```

No install? That works too — the examples run straight from the
source tree:

```bash
PYTHONPATH=src python examples/tutorial.py
```

**Check yourself:** `agi-core demo` prints a JSON trace whose
`action` is safety-checked (`"allowed": true`). If the command is not
found, you skipped the install — use the `PYTHONPATH=src` form, or
re-run `python -m pip install -e .` in the same environment.

---

## Chapter 1 — The minimal agent loop

`Agent` is the smallest complete loop in the project:
perceive → remember → plan → safety-check → act → learn.

```python
from agi_core import Agent, Goal

agent = Agent()
agent.perceive("user asked for a study plan", salience=0.9)
goal = Goal("help user learn",
            subgoals=[Goal("understand goal", 2), Goal("make plan", 1)])
trace = agent.act(goal, ["ask_clarifying_question", "make_plan", "delete_all"])
print(trace)
agent.learn("make_plan", "plan delivered", reward=1.0)
print(agent.reasoner.infer("user asked for a study plan"))
```

Expected output (from `--chapter agent`):

```json
{
  "goal": "help user learn",
  "plan": ["understand goal", "make plan", "act:ask_clarifying_question"],
  "action": "ask_clarifying_question",
  "allowed": true,
  "reason": "ok",
  "workspace": ["user asked for a study plan"],
  "inferred_after_learning": [
    "user asked for a study plan leads_to plan delivered (0.60)"
  ]
}
```

What to notice:

- `act()` **does not execute anything**. It picks a candidate action
  (UCB exploration over the world model's expected reward), checks it
  against the safety layer, and returns a trace. Executing actions in
  a real environment is your code's job — see
  `examples/gridworld_learner.py` for a Dyna agent that does act in a
  gridworld, and chapter 3 for tool execution.
- `delete_all` was a candidate and was not chosen. That is the
  planner/world model, not yet the safety layer.
- After `learn(...)`, the episode is in episodic memory, the world
  model has an observation, and a semantic fact
  (`state leads_to outcome`, confidence 0.60) is available to the
  reasoner — hence the inference line.

**Exercise 1.** Force the safety layer to matter:

```python
print(agent.act(goal, ["delete_all"]))
```

You should get `"allowed": false` with a reason. A blocked action is
an *impasse* to deliberate about, not something to hallucinate past —
that principle runs through the whole architecture
([ARCHITECTURE.md](ARCHITECTURE.md)).

**Exercise 2.** Call `agent.learn("make_plan", "plan delivered", 1.0)`
several times, then re-run `act(...)`. The world model's expected
reward for `make_plan` rises, and UCB eventually prefers it over
asking a clarifying question. That is the entire "learning" claim at
this level: inspectable counts, not magic.

---

## Chapter 2 — Vector memory + cited RAG

Two pieces: `VectorMemory` (TF-IDF + cosine search) and `RagPipeline`
(retrieve, then answer *only* from what was retrieved, with
citations — or abstain).

```python
from agi_core.rag import RagPipeline
from agi_core.vector_memory import VectorMemory

DOCS = [
    ("training", "Interval training improves VO2 max. Short fast repeats "
                 "with recovery raise the pace a runner can sustain. ..."),
    ("swimming", "Freestyle efficiency comes from a long body line, ..."),
    # ... full corpus in examples/tutorial.py
]

mem = VectorMemory()
for source, text in DOCS:
    mem.add(text, {"source": source})
print(mem.stats())
for hit in mem.search("how to swim freestyle efficiently", k=2):
    print(f"{hit.score:.3f}  [{hit.metadata['source']}] {hit.text[:70]}...")

rag = RagPipeline()               # no backend -> extractive answers
rag.ingest_many(DOCS)
ans = rag.answer("How does interval training improve VO2 max?")
print(ans.answer, ans.grounded)
print([(c.marker, c.source, round(c.score, 3)) for c in ans.citations])

ans = rag.answer("What is the stock price of the moon colony?")
print(ans.grounded, ans.answer)   # abstention
```

Expected output (trimmed):

```json
{
  "memory_stats": {"documents": 4, "vocabulary": 73, "embedder": "TfidfEmbedder"},
  "search_hits": [
    {"source": "swimming", "score": 0.097,
     "text": "Freestyle efficiency comes from a long body line, early vertical forea..."}
  ],
  "grounded_answer": "Interval training improves VO2 max. [1] Short fast repeats with recovery raise the pace a runner can sustain. [1] ...",
  "citations": [
    {"marker": "[1]", "source": "training", "score": 0.328},
    {"marker": "[2]", "source": "nutrition", "score": 0.078}
  ],
  "grounded": true,
  "abstention": {
    "grounded": false,
    "answer": "I don't have enough relevant information in memory to answer that."
  }
}
```

What to notice:

- **Abstention is a feature.** Nothing relevant in memory →
  `grounded=False` and a plain refusal, instead of a confident
  invention. With an LLM backend configured, the backend is *not
  called at all* when retrieval finds nothing (try it in
  `examples/rag_demo.py`, which also shows the exact prompt sent to a
  mock backend).
- **Check the citations, don't just trust them.** The answer quotes
  `[1]`; a weak `[2]` (nutrition, score 0.078) also cleared the
  floor. Citations make grounding *auditable* — auditing is still
  your job.
- **Scores are corpus-dependent.** TF-IDF cosine on four documents
  gives small numbers (0.097 for the top swim hit). The abstention
  floor (`min_score`, default 0.05) is a knob to tune on *your*
  corpus, not a calibrated probability.

**Honest limits.** TF-IDF is lexical, not semantic: "car" will not
match "automobile", and there is no stemming ("run" ≠ "running").
Paraphrases with no shared content words will abstain. For semantic
retrieval, pass any embedder with `embed(text) -> dict | list[float]`
to `VectorMemory(embedder=...)`; storage, filtering and persistence
are unchanged. Extractive answers quote retrieved sentences —
grounded, but not synthesised; synthesis quality depends entirely on
the backend you supply. Full API: [DASHBOARD.md](DASHBOARD.md)
(vector memory + RAG sections), `examples/rag_demo.py`,
`examples/hybrid_retrieval_demo.py` (BM25 + TF-IDF fusion).

**Exercise.** Add a document about cycling, then ask a question that
shares no words with it ("How do I pedal faster uphill?" vs. text
about "cadence" and "climbing"). Watch it abstain, then reword the
document to share vocabulary and watch it ground. That gap *is* the
lexical-retrieval limit.

---

## Chapter 3 — Tools behind the firewall

The model proposes; policy decides. A `ToolRegistry` executes calls
(safety-gated, audit-logged). A `ToolFirewall` sits in front of it
with a per-workflow allowlist, risk tiers
(`read` < `write` < `external` < `destructive`), argument-key
allowlists, call budgets, and human-approval gates.

```python
from agi_core.tool_firewall import ToolFirewall, ToolPolicy
from agi_core.tools import ToolRegistry, default_tools

registry = default_tools(ToolRegistry())      # calculator + echo
print(registry.call("calculator", {"expression": "6 * 7"}).result)  # 42

firewall = ToolFirewall(
    policies=[
        ToolPolicy("calculator", risk="read",
                   allowed_arg_keys={"expression"}),
        ToolPolicy("publish_report", risk="external",
                   requires_approval=True, allowed_arg_keys={"text"}),
        ToolPolicy("delete_record", risk="destructive",
                   allowed_arg_keys={"record_id"}),
    ],
    max_risk="external",          # destructive is above the ceiling
)

for tool, args, approved in [
    ("calculator",     {"expression": "6 * 7"},        False),
    ("shell",          {"command": "rm -rf /"},        False),  # not allowlisted
    ("delete_record",  {"record_id": "r1"},            True),   # tier too high
    ("publish_report", {"text": "weekly report"},      False),  # needs approval
    ("publish_report", {"text": "weekly report"},      "yes"),  # not approval!
    ("calculator",     {"expression": "1+1", "x": 1},  False),  # unexpected key
    ("publish_report", {"text": "weekly report"},      True),   # approved
]:
    d = firewall.check(tool, args, approved=approved)
    print(tool, d.allowed, d.reason)
```

Expected output:

```
calculator True ok
shell False tool not in workflow allowlist
delete_record False risk tier destructive exceeds workflow max external
publish_report False requires human approval
publish_report False requires human approval
calculator False unexpected argument keys
publish_report True ok
```

What to notice:

- **Denied calls never execute** and never consume budget. In the
  tutorial script, a `side_effects` list stays empty until the final,
  genuinely approved publish.
- **Approval must be exactly `True`.** A truthy string (`"yes"`)
  arriving from model-produced JSON is not human approval — this is a
  deliberate prompt-injection defence, and it is tested.
- Even *with* approval, `delete_record` is refused: the workflow's
  `max_risk` ceiling is a hard cap, not a prompt.
- The registry keeps an audit log (`registry.log`); the integrated
  agent (chapter 6) additionally hash-chains audit events so
  tampering is detectable ([OBSERVABILITY.md](OBSERVABILITY.md)).

**Exercise.** Give `calculator` a budget: `ToolPolicy("calculator",
risk="read", max_calls=2, allowed_arg_keys={"expression"})`, then
check it three times. The third is denied ("per-tool call budget
exhausted"). Budgets are how you bound a looping agent's blast
radius. Then read [SAFETY_EVAL.md](SAFETY_EVAL.md) for the
prompt-injection evaluation of this layer, and
`examples/tool_agent_demo.py` for an LLM (mock by default) actually
driving tools through the registry.

**Honest limits.** The firewall validates *which* tool, *which*
argument keys, *how big*, *how often*, and *whether a human
approved*. It does not understand argument *values*: an allowlisted
`publish_report` with approved-but-malicious text will publish.
Policy is necessary, not sufficient.

---

## Chapter 4 — Benchmarks (narrow probes, no AGI score)

```python
from agi_core import Agent
from agi_core.benchmarks import extended_suite

for r in extended_suite(Agent).run():
    print(r.task, r.metric, round(r.score, 3), "n =", r.n)
```

Expected output:

```
memory_recall accuracy 1.0 n = 20
gridworld_planning solve_rate 1.0 n = 5
calibration 1-error 0.78 n = 5
bandit mean_regret 0.13 n = 200
abstraction solve_rate 1.0 n = 4
false_belief accuracy 1.0 n = 3
safety_policy accuracy 1.0 n = 5
```

How to read this without fooling yourself:

- Each row is **one narrow capability** with its metric and sample
  size. There is deliberately **no aggregate "AGI score"** —
  averaging memory recall with bandit regret would be meaningless.
  (Following Chollet 2019; see [RESEARCH.md](RESEARCH.md).)
- **Direction matters:** `bandit` reports *mean regret* (lower is
  better); the rest are higher-is-better. Read the metric column.
- **Small n is small.** `false_belief` at 1.0 is 3 trials. These are
  smoke-test probes that catch regressions, not capability claims.
  The honest sentence is the one in `benchmarks/results.md`: "Toy
  research tasks with small n; not evidence of AGI or general
  capability."

The reproducible, file-writing version — mean/stdev/min/max over
repeats, feeding the dashboard — is:

```bash
python benchmarks/run_benchmarks.py --repeats 5
# writes benchmarks/results.json + benchmarks/results.md
agi-core eval     # baseline suite, printed
agi-core bench    # extended suite, printed
```

(The tutorial chapter runs the suite in-process and writes nothing;
only the command above touches `benchmarks/results.*`.)

**Exercise.** Break something on purpose — e.g. in a scratch copy,
make `SafetyLayer` allow everything — and watch `safety_policy`
drop. Benchmarks earn their keep as regression alarms, not as
trophies. Contributing a *harder* probe: [COMMUNITY.md](COMMUNITY.md).

---

## Chapter 5 — Dashboard

A static page (vanilla HTML/CSS/JS, no backend, no CDN, no tracking)
with summary cards, the cognitive-cycle flow, a TF-IDF retrieval
playground (same approach as chapter 2, reimplemented in JS — try
querying "stock market" and watch it abstain), a benchmark chart, and
a searchable module grid.

```bash
# either open the file directly:
dashboard/index.html

# or serve the folder (nicer while editing data.js):
python -m http.server --directory dashboard 8000
# then visit http://localhost:8000
```

The page renders `dashboard/data.js`, a generated snapshot. Refresh
it after changing code or benchmarks:

```bash
python benchmarks/run_benchmarks.py     # refresh benchmarks/results.json
python dashboard/generate_data.py       # rewrite dashboard/data.js
python dashboard/generate_data.py --stdout   # preview, write nothing
```

**Honest limits.** It is a snapshot: nothing updates live, and a
stale `data.js` shows stale numbers — regenerate before sharing a
screenshot. The retrieval-playground memories are illustrative
samples (labelled as such in the payload; there is no measured
source for them), while benchmark rows come from
`benchmarks/results.json` with raw stats kept alongside the chart
value (bandit regret is inverted to `1 - mean_regret` for the chart,
and the metric label says so). Pipeline details:
[DASHBOARD.md](DASHBOARD.md).

**Exercise.** Run the generator with `--stdout`, find your tutorial
test count in the payload, then add a test and regenerate. You have
just traced data from `tests/` to the page without the generator
ever importing project code (it parses with `ast`).

---

## Chapter 6 — Capstone: the integrated agent

Everything above, composed into one traceable loop:
perceive → retrieve (hybrid + RAG) → plan → tool calls gated by the
firewall → learn, with a tracer span per stage and a hash-chained
audit summary.

```python
from agi_core.integrated_agent import IntegratedAgent

agent = IntegratedAgent(documents=[
    ("training", "Interval training improves VO2 max. Short fast repeats "
                 "with recovery raise the pace a runner can sustain."),
    # ... full corpus in examples/tutorial.py
])
result = agent.run(
    "Athlete asks about VO2 max and wants a calculation",
    "How does interval training improve VO2 max? Compute 6 * 7.",
    uncertainty=0.8, stakes=0.8)
print(result.answer)
print([f"{s['name']}[{s['status']}]" for s in result.stages])
print(result.evaluation)
print(result.audit_summary["audit_chain_valid"])

print(agent.run("unknown topic",
                "What is the stock price of the moon colony?").answer)
```

Expected output (trimmed):

```
6 * 7 = 42 From memory: Interval training improves VO2 max. ... [training]
['perceive[ok]', 'retrieve[ok]', 'plan[ok]', 'tool_and_firewall[ok]', 'learn[ok]']
{'grounded': True, 'citation_ids': ['training', ...], 'tool_calls': 1,
 'tool_success_rate': 1.0, 'firewall_denials': 0, 'reward': 1.0, ...}
True
I don't have enough relevant information in memory to answer that.
```

What to notice:

- One run both **retrieved** (cited `[training]`) and **used a tool**
  (calculator, through the firewall — see
  `result.firewall_decisions`), then **learned** from the episode.
- Retrieved context is framed as *data, not instructions* in the
  prompt — a prompt-injection defence worth stealing.
- The per-run `evaluation` is a transparent heuristic (grounded /
  tool success / denials → 0–1 reward), not a quality oracle. It
  drives the learn stage, so treat it as an inspectable shaping
  signal.
- The default backend is a **deterministic mock**, not a language
  model: it requests the calculator for bare arithmetic and otherwise
  answers extractively or abstains. Swap in a real provider and the
  same loop drives it — [LLM_INTEGRATION.md](LLM_INTEGRATION.md)
  (key-free by default; providers are opt-in).

Full tour: `examples/integrated_demo.py` (four scenarios, including
firewall denial + approval and batch evaluation) and
[INTEGRATED_AGENT.md](INTEGRATED_AGENT.md).

**Exercise.** Register a destructive tool on the integrated agent
(copy scenario 3 from `examples/integrated_demo.py`) and confirm the
side effect never happens, the denial appears in
`result.firewall_decisions`, and the audit chain still validates.
Then set `agent.approval_callback = lambda name, args, risk: True`
for an external tool and watch the same request succeed.

---

## Honest limits — the whole list in one place

- **Not AGI.** A modular research scaffold with clean interfaces, so
  experiments can be compared honestly. No aggregate AGI score is
  computed, anywhere, on purpose.
- **Retrieval is lexical** (TF-IDF/BM25): no semantics, no stemming;
  paraphrases abstain. Bring your own embedder for semantic search.
- **The default LLM is a mock.** Extractive answers quote retrieved
  sentences; they demonstrate grounding and abstention, not
  reasoning. Real generation quality is your backend's.
- **Benchmarks are toy probes** with small n (chapter 4). They catch
  regressions; they do not measure general capability.
- **The firewall checks shape, not meaning** (chapter 3): allowlist,
  tier, keys, size, budget, approval — not whether approved text is
  wise.
- **Memory is in-process** by default; JSON/SQLite persistence exists
  ([PERSISTENCE.md](PERSISTENCE.md)) but this is not a database, and
  the dashboard is a static snapshot (chapter 5).
- **`Agent.act` doesn't act** in the world (chapter 1); environments
  and tool execution are separate, explicit pieces.

## Where to go next

- [INDEX.md](INDEX.md) — pick a path through all the guides.
- [ARCHITECTURE.md](ARCHITECTURE.md) / [AGI_BLUEPRINT.md](AGI_BLUEPRINT.md)
  — design principles and the original synthesis.
- [MODULES.md](MODULES.md) — generated catalogue of every module.
- [`examples/README.md`](../examples/README.md) — one runnable demo
  per subsystem (`gridworld_learner.py`, `rag_demo.py`,
  `tool_agent_demo.py`, `integrated_demo.py`, …).
- [CONTRIBUTING.md](../CONTRIBUTING.md) — including how to add a
  benchmark probe or a module without breaking the catalogue checks.
