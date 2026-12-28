# Changelog

## Unreleased (0.5.0)
- Provider-agnostic LLM backends (OpenAI-compatible, Anthropic, Ollama, mock; env-only keys)
- Tool-using agent with safety/audit, vector memory (TF-IDF) + RAG with citations
- Static web dashboard, reproducible benchmark runner (results JSON/Markdown)
- Community health files: CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, issue/PR templates

## 0.3.0
- Memory stream (recency/importance/relevance) + tiered memory
- ARC-style abstraction tasks + program-search solver
- Tree-of-thoughts deliberation, self-model, mental simulation
- Few-shot concept learning, RND curiosity, ECE calibration
- Episodic control, trajectory logging with budgets/loop detection
- Extended benchmarks and Dyna ablation example
  (planning 0/5/20 steps: 638/326/254 total steps over 15 episodes)

## 0.2.0
- Perception, attention/workspace, drives, curiosity, events
- Q-learning + Dyna, procedural memory/skills, inference, activation
- Tools + audit, LLM backend + ReAct, language, persistence, embeddings
- Search/MCTS, environments, evaluation, multi-agent, reflection, ToM
- Predictive coding, active-inference toy, HTN, policy engine
- Cognitive cycle, config, CLI

## 0.1.0
- Initial scaffold: memory, world model, planner, safety, metacognition

## 0.4.0 — AGI Blueprint
- docs/AGI_BLUEPRINT.md original design synthesis with honest limits
- Configurator/executive, options framework, consolidation/replay,
  cost critic with intrinsic floor, generalisation EvalCards/frontier,
  learning-progress curiosity, independent verification,
  compute-optimal test-time allocation, cognitive map, continual metrics
- BlueprintAgent integration + demo + benchmark; tests expanded
