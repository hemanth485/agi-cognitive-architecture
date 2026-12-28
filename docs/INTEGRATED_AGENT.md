# Integrated agent

`agi_core.integrated_agent.IntegratedAgent` composes the existing modules
into one traceable loop instead of adding another parallel agent:

```
perceive -> retrieve -> plan -> tool + firewall -> learn
   |           |          |            |              |
 Agent      Hybrid     Blueprint    ToolAgent +    Blueprint
 working    Retriever  Agent        MockChat-      learn +
 memory     + RAG      cycle        Backend +      consolidation
                                    ToolFirewall
                    \________ Tracer spans + hash-chained audit ________/
```

Everything runs **offline with no API key** by default. This is a
research scaffold for inspecting how the pieces interact, not a claim of
achieved AGI.

## Quickstart

```bash
PYTHONPATH=src python3 examples/integrated_demo.py          # 4 scenarios
PYTHONPATH=src python3 examples/integrated_demo.py --json   # full result
```

```python
from agi_core.integrated_agent import IntegratedAgent

agent = IntegratedAgent(documents=[
    ("train", "Interval training improves VO2 max and sustainable pace."),
])
result = agent.run(
    "Athlete asks about VO2 max and wants a calculation",
    "How does interval training improve VO2 max? Compute 6 * 7.",
    uncertainty=0.8, stakes=0.8)
print(result.answer)        # "6 * 7 = 42 From memory: ... [train]"
print(result.evaluation)    # grounded, tool success, denials, reward
print(result.audit_summary) # spans, audit events, chain validity, trace id
```

Import from `agi_core.integrated_agent` directly; the package
`__init__` does not re-export it yet.

## The loop

| Stage | What happens | Component |
| --- | --- | --- |
| `perceive` | Observation enters working memory with salience from `uncertainty` | `Agent.perceive` (via `BlueprintAgent.core`) |
| `retrieve` | Hybrid BM25 + TF-IDF search (RRF-fused) plus an extractive, cited RAG draft over the **same** `VectorMemory` | `HybridRetriever`, `RagPipeline` |
| `plan` | Configurator picks reactive/deliberative mode and spends compute; planner + cost-critic choose an action; the safety layer checks it | `BlueprintAgent.cycle` |
| `tool_and_firewall` | The backend *requests* tool calls; each one is decided by the firewall before the safety-gated registry may execute it | `ToolAgent`, `MockChatBackend`, `ToolFirewall`, `ToolRegistry` |
| `learn` | Episode, world model, semantic fact, cost critic and configurator update; the episode is indexed back into retrieval memory; consolidation replays it | `BlueprintAgent.learn` / `sleep` |

Details worth knowing:

- **Retrieved context is framed as data, not instructions** in the task
  prompt (a prompt-injection defence), with document ids to cite. Hits
  must share at least one content token with the query: BM25 has no
  stopword removal, so without that floor "what is the …?" would
  "ground" an answer in any document containing *the*.
- **A safety-blocked plan never reaches the backend.** If the planned
  action fails the `SafetyLayer` check (e.g.
  `candidate_actions=["delete_all"]`), the run ends as
  `finish_reason="safety_blocked"` with no tool calls, and the blocked
  attempt is still learned from (reward 0).
- **The default backend is a deterministic mock**, not a language
  model: it requests the calculator for a bare arithmetic expression,
  requests `search_memory` when nothing was retrieved, otherwise answers
  extractively from the retrieved context or abstains ("I don't have
  enough relevant information in memory to answer that."). Pass any
  chat backend (see [LLM_INTEGRATION.md](LLM_INTEGRATION.md)) for real
  generation; this module never reads API keys itself.
- Default tools are `calculator`, `echo`, `word_count` and
  `search_memory`, guarded by the blueprint core's `SafetyLayer`.

## Firewall and approval

The model proposes; policy decides. `ToolAgent` executes through a
registry facade that consults `ToolFirewall` first:

- tools not in the workflow allowlist are denied — including tools
  registered directly on the registry after construction. Use
  `agent.register_tool(tool, risk_tier=..., requires_approval=...)` to
  register a tool and its policy atomically;
- risk tiers (`read` < `write` < `external` < `destructive`) above the
  agent's `max_risk` (default `"write"`) are denied outright;
- unexpected argument keys, oversized arguments and exhausted
  per-tool/total budgets are denied (budgets accumulate across runs on
  one agent instance);
- when a policy requires approval — or the registry risk / safety layer
  does — `approval_callback(name, arguments, risk) -> bool` is asked at
  most once per call. Without a callback (or with `approved_tools`
  pre-approval), approval-gated calls are refused. A callback that
  raises is treated as a refusal.

Denied calls never execute: the refusal is returned to the model as a
tool error it can react to, recorded in `result.firewall_decisions`,
the registry audit log, a `policy.firewall` span and a hash-chained
audit event. Default firewall policies are derived from the registry
(tier from tool risk, argument allowlist from required args, approval
required at risk ≥ 0.7); supply your own `ToolFirewall` to override.

## Result, evaluation and audit

`run()` returns an `IntegratedResult`: `answer`, `finish_reason`,
ordered `stages` (status + duration + detail), `retrieved` hits, the
`rag` draft with citations, the `blueprint` plan/mode/action,
`tool_executions`, `firewall_decisions`, `evaluation`, `learned` and
`audit_summary`. `result.to_dict()` is JSON-serialisable with every
string secret-redacted (spans, audit events and learned outcomes are
redacted too; a secret in the observation is never persisted to
episodic/semantic/retrieval memory).

The per-run `evaluation` is a transparent heuristic, not a quality
oracle: grounded (any retrieved hit or grounded RAG draft), tool
success rate, firewall denials, and a 0–1 reward (0.4 finished answer +
0.3 grounded + 0.3 tool success, half credit when no tool was needed,
− 0.1 per denial capped at 0.3). That reward
drives the learn stage, so treat it as an inspectable shaping signal.

Batch evaluation with labelled cases, each on a fresh agent by default:

```python
from agi_core.integrated_agent import evaluate_integrated

report = evaluate_integrated([
    {"name": "grounded", "observation": "question",
     "goal": "How does interval training improve VO2 max?",
     "documents": [("train", "Interval training improves VO2 max.")],
     "expect": ["VO2"], "expect_docs": ["train"], "grounded": True},
    {"name": "abstain", "observation": "question",
     "goal": "What is the stock price of the moon colony?",
     "expect": ["don't have enough"], "grounded": False},
])
# report: n, success_rate, grounded_rate, mean_reward,
# total_tool_calls, total_firewall_denials, audit_chain_valid, cases[...]
```

Cases may also assert `expect_denied_tools` and `expect_finish`.
`agent.evaluate(cases)` runs cases sequentially on one agent (state
carries over, so later cases can retrieve earlier episodes), and
`agent.evaluate_retrieval(cases, k=...)` reports Recall@k / MRR / nDCG
of the hybrid retriever via the existing `retrieval_metrics`. A mean
over a handful of cases is a smoke test, not a benchmark claim — the
per-case detail is kept in the report for that reason.

## Customising

Every component is injectable: `backend`, `blueprint`, `retriever`,
`rag`, `registry`, `firewall`, `tracer`, plus `approval_callback`,
`approved_tools`, `max_risk`, `tool_budget`, `top_k`, `max_steps`,
`max_tool_calls`, `learn_into_memory` and `consolidate`.
`backend`, `approval_callback` and `approved_tools` are public
attributes that may be swapped between runs (the demo does this).

Two wiring notes:

- Hybrid retrieval and RAG share one `VectorMemory` by default, so a
  document added once (`add_document` / `add_documents` / the
  `documents=` constructor argument) is visible to BM25, vector search
  and RAG citations with the same id. If you supply a `RagPipeline`
  whose memory already holds documents, those have no BM25 entries
  (vector search still finds them); documents added through the agent
  are indexed in both. If you supply disjoint retriever/RAG stores,
  `add_document` dual-ingests so RAG can still cite.
- `BlueprintAgent.cycle` perceives internally; the integrated loop
  perceives first (so retrieval is genuinely after perception) and then
  de-duplicates the staging percept from working memory.

## Limitations

- Retrieval is lexical (BM25 + TF-IDF), not semantic; paraphrases with
  no shared content tokens will abstain rather than answer.
- The mock backend's extractive answers quote the top retrieved
  passage; they demonstrate grounding and abstention, not reasoning.
- The blueprint plan (mode/action/compute) is executive accounting and
  a safety gate; it does not constrain which tools the backend may
  request — the firewall does that.
- Memory, firewall budgets and tracer/audit history accumulate on one
  instance by design; construct a fresh agent for isolated runs.
