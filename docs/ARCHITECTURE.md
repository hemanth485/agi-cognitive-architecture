# Architecture

## Design principles
1. Modularity over monoliths: each cognitive function is replaceable.
2. Inspectability: every decision carries a trace (percepts, memories retrieved, plan, risk score).
3. Uncertainty first: modules report confidence; the metacognitive layer decides when to ask, explore, or abstain.
4. Safety as a layer, not a prompt: deterministic checks wrap learned components.
5. Evaluation-driven development: capabilities are claimed only with reproducible tasks.

## Modules
- Perception: normalises raw inputs into typed percepts with salience.
- Working memory: capacity-limited global workspace (default 7±2 items).
- Episodic memory: timestamped experience records with retrieval by similarity and recency.
- Semantic memory: subject-predicate-object facts with confidence and provenance.
- World model: transition predictions P(next_state | state, action).
- Planner: hierarchical goal decomposition + search over predicted outcomes.
- Reasoner: rule-based inference over semantic memory; pluggable LLM backend interface.
- Learner: updates semantic facts and world-model statistics from outcomes.
- Safety: risk scoring, allowlists, approval gates.
- Metacognition: calibration tracking (predicted vs actual success).

## References (starting points)
- Newell, Unified Theories of Cognition (Soar)
- Anderson, ACT-R
- Baars, Global Workspace Theory
- Friston, free-energy / predictive processing
- Sutton & Barto, Reinforcement Learning (model-based methods)
- Lake et al., Building machines that learn and think like people (2017)
- Chollet, On the Measure of Intelligence (2019)
