# Architecture

## Design principles
1. Modularity over monoliths: each cognitive function is replaceable.
2. Inspectability: every decision carries a trace (percepts, workspace
   winners, plan, risk score, impasses).
3. Uncertainty first: modules report confidence; metacognition decides
   when to ask, explore, abstain, or act.
4. Safety as a layer, not a prompt: deterministic policy checks wrap
   learned/LLM components, with an audit log.
5. Evaluation-driven development: capabilities claimed only with
   reproducible tasks and sample sizes.

## The cognitive cycle
`cognitive_cycle.CognitiveCycle.step()` runs one logged cycle:
1. **Predict/perceive** — observation normalised, salience and
   prediction error computed (`perception`).
2. **Compete** — perception, episodic retrievals, drive goals and
   reflection lessons bid for the global workspace (`attention`);
   winners are broadcast on the event bus (`events`).
3. **Decide** — planner/world model propose an action; safety checks
   it. No candidate or a blocked action is a Soar-style **impasse**,
   triggering deliberation instead of a hallucinated action.
4. **Learn** — episode stored, world model updated, drives/affect
   updated, verbal reflection lesson written, intrinsic (curiosity)
   reward computed.

## Memory systems
- Working memory: capacity-limited workspace (`memory.WorkingMemory`).
- Episodic: timestamped experiences, similarity+recency retrieval.
- Semantic: subject-predicate-object facts with confidence/provenance.
- Procedural: productions with learned utility; skills compiled from
  successful traces (`procedural`).
- Activation: ACT-R base-level + spreading activation with fan effect
  (`activation`).
- Consolidation: replay episodes into semantic regularities
  (`learning.Consolidator`), per complementary learning systems.

## Learning and planning
Q-learning, Dyna simulated replay, HTN decomposition, BFS/A*/MCTS
search, automatic curriculum at the edge of competence, curiosity as
forward-model prediction error + novelty.

## Safety
`SafetyLayer` risk scoring plus `PolicyEngine` declarative
deny/approve/allow rules with audit log. High-risk tools require human
approval. Tool errors are data, not crashes.

## Limitations
See RESEARCH.md. Hand-authored productions don't scale, tabular models
don't generalise to open worlds, embeddings are a transparent baseline.
