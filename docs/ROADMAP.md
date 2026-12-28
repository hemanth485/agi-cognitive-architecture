# Roadmap

## v0.1 — Core scaffold (done)
Memory (working/episodic/semantic), world model, planner, safety,
metacognition, tests.

## v0.2 — Expanded architecture (done)
Perception, attention/global workspace, drives, curiosity, events,
Q-learning + Dyna, procedural memory/skills, inference/causal graphs,
ACT-R activation, tools + audit, LLM backend + ReAct, language,
persistence, embeddings, BFS/A*/MCTS, environments, evaluation
harness + benchmarks, multi-agent, reflection, theory of mind,
predictive coding + active-inference toy, HTN, policy engine,
cognitive cycle, CLI, memory stream + tiered memory, abstraction
tasks, tree-of-thoughts, self-model, mental simulation.

## v0.4 — AGI Blueprint (done)
Configurator, options, consolidation, cost critic, generalisation
EvalCards, learning-progress curiosity, verification, compute allocation.

## v0.5 — Usable agent stack (done)
Provider-agnostic LLM backends, tool agent + firewall, vector memory,
hybrid BM25+vector retrieval, RAG with citations, SQLite persistence,
integrated agent loop, tracing/audit, local API server, static dashboard,
reproducible benchmarks/ablations, safety eval, community/docs.

## Next research directions
- Learned productions: LLM-proposed rules verified by execution,
  compiled into procedural memory with utility tracking.
- Neural world model behind the tabular interface; latent dynamics.
- Vector episodic retrieval with a real embedding backend.
- Ablation studies: remove each mechanism, measure benchmark deltas.
- Continual-learning evaluation: interference and consolidation over
  long task sequences.
- Multi-agent communication protocols and emergent conventions.
- Safety evaluation: policy compliance under adversarial prompts.

## Non-goals
Claiming AGI, consciousness, or human-like understanding from toy
benchmarks. Every capability claim needs a reproducible task, a
sample size, and a failure report.
