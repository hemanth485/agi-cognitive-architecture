# Module catalogue

<!-- GENERATED FILE — do not edit by hand.
     Regenerate: python3 scripts/generate_module_catalogue.py
     Verify:     python3 scripts/generate_module_catalogue.py --check -->

Every module under `src/agi_core/`, generated from the source by
[`scripts/generate_module_catalogue.py`](../scripts/generate_module_catalogue.py)
(AST parsing only; nothing is imported). Summaries are the first paragraph of
each module docstring, falling back to the first documented public
class/function. Start from the [documentation index](INDEX.md) for
narrative guides; this page is the reference map.

**68 modules · 7,023 lines of Python** · undocumented so far: `metacognition`, `planner`

## Integration & entry points (8)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core`](../src/agi_core/__init__.py) | AGI Cognitive Architecture core package. | `Agent`, `EpisodicMemory`, `SemanticMemory`, `WorkingMemory`, `Goal`, `Planner`, `SafetyLayer`, `WorldModel`, `CognitiveCycle`, `AgentConfig`, `AttentionMechanism`, `CuriosityModule`, `DriveSystem`, `QLearner`, `DynaAgent`, `ToolRegistry`, `EvalSuite`, `default_suite`, `Configurator`, `Option`, `OptionLibrary`, `Consolidator`, `CostCritic`, `EvalCard`, `BlueprintAgent`, `ChatBackend`, `MockChatBackend`, `backend_from_env`, `ToolAgent`, `VectorMemory`, `TfidfEmbedder`, `RagPipeline` | `agent`, `attention`, `blueprint_agent`, `cognitive_cycle`, `config`, `configurator`, `consolidation`, `cost_critic`, `curiosity`, `drives`, `evaluation`, `generalization`, `learning`, `llm_backend`, `memory`, `options`, `planner`, `rag`, `safety`, `tool_agent`, `tools`, `vector_memory`, `world_model` | 36 |
| [`agi_core.agent`](../src/agi_core/agent.py) | Perceive -> remember -> plan -> safety-check -> act -> learn loop. (from `Agent`; no module docstring yet) | `Agent` | `memory`, `metacognition`, `planner`, `reasoner`, `safety`, `world_model` | 46 |
| [`agi_core.blueprint_agent`](../src/agi_core/blueprint_agent.py) | Integrated blueprint agent: configurator + workspace + world model + options + cost critic + consolidation + safety. Inspectable trace per cycle. | `BlueprintAgent` | `agent`, `configurator`, `consolidation`, `cost_critic`, `planner` | 40 |
| [`agi_core.cli`](../src/agi_core/cli.py) | Command-line interface: demo, eval, inspect. | `main` | `benchmarks`, `cognitive_cycle`, `evaluation`, `server` | 44 |
| [`agi_core.cognitive_cycle`](../src/agi_core/cognitive_cycle.py) | The cognitive cycle: predict -> compete -> decide -> act -> learn. | `CognitiveCycle` | `attention`, `config`, `curiosity`, `drives`, `events`, `perception`, `reflection` | 66 |
| [`agi_core.config`](../src/agi_core/config.py) | Agent configuration: explicit, inspectable hyperparameters. | `AgentConfig` | — | 20 |
| [`agi_core.integrated_agent`](../src/agi_core/integrated_agent.py) | End-to-end integrated agent: one traceable cognitive loop. | `IntegratedResult`, `IntegratedAgent`, `evaluate_integrated` | `blueprint_agent`, `hybrid_retrieval`, `llm_backend`, `rag`, `retrieval_metrics`, `tool_agent`, `tool_firewall`, `tools`, `tracing`, `vector_memory` | 949 |
| [`agi_core.server`](../src/agi_core/server.py) | Local JSON HTTP API (stdlib only). For demos/dashboard; not production-hardened. | `App`, `make_handler`, `serve` | `hybrid_retrieval`, `tracing` | 56 |

## Perception, attention & workspace (3)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core.attention`](../src/agi_core/attention.py) | Attention: competition for the global workspace (Baars; Dehaene). | `Bid`, `AttentionMechanism` | — | 32 |
| [`agi_core.events`](../src/agi_core/events.py) | Event bus: decoupled communication between cognitive modules. | `Event`, `EventBus` | — | 28 |
| [`agi_core.perception`](../src/agi_core/perception.py) | Perception: normalise raw inputs into typed, salience-scored percepts. | `Observation`, `TextPerceptor`, `MultiModalPerceptor` | — | 48 |

## Memory & retrieval (12)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core.activation`](../src/agi_core/activation.py) | ACT-R style activation: base-level learning + spreading activation. | `Chunk`, `base_level`, `ActivationMemory` | — | 38 |
| [`agi_core.consolidation`](../src/agi_core/consolidation.py) | Consolidation: prioritised interleaved replay (CLS logic). | `ReplayItem`, `Consolidator` | `memory` | 39 |
| [`agi_core.embeddings`](../src/agi_core/embeddings.py) | Lightweight text embeddings (bag-of-words + cosine) with no dependencies. | `tokenise`, `BowEmbedder`, `cosine`, `VectorStore` | — | 41 |
| [`agi_core.episodic_control`](../src/agi_core/episodic_control.py) | Model-free episodic control (Blundell et al., 2016). | `EpisodicControl` | — | 23 |
| [`agi_core.hybrid_retrieval`](../src/agi_core/hybrid_retrieval.py) | Hybrid retrieval: BM25 lexical + TF-IDF vector, fused with Reciprocal Rank Fusion. | `BM25Index`, `reciprocal_rank_fusion`, `HybridRetriever` | `vector_memory` | 113 |
| [`agi_core.memory`](../src/agi_core/memory.py) | Capacity-limited global workspace. (from `WorkingMemory`; no module docstring yet) | `Percept`, `WorkingMemory`, `Episode`, `EpisodicMemory`, `Fact`, `SemanticMemory` | — | 58 |
| [`agi_core.memory_stream`](../src/agi_core/memory_stream.py) | Memory stream with recency/importance/relevance retrieval. | `MemoryRecord`, `MemoryStream`, `TieredMemory` | — | 95 |
| [`agi_core.persistence`](../src/agi_core/persistence.py) | Persistence: save/load agent memory to JSON (inspectable, portable). | `save_agent`, `load_agent` | `memory` | 30 |
| [`agi_core.rag`](../src/agi_core/rag.py) | Retrieval-augmented generation (RAG) over :class:`VectorMemory`. | `chunk_text`, `Citation`, `RagAnswer`, `RagPipeline` | `embeddings`, `vector_memory` | 325 |
| [`agi_core.retrieval_metrics`](../src/agi_core/retrieval_metrics.py) | Retrieval evaluation: Recall@k, MRR, nDCG. Small labelled sets, honest n. | `recall_at_k`, `reciprocal_rank`, `ndcg_at_k`, `evaluate_retriever` | — | 58 |
| [`agi_core.sqlite_memory`](../src/agi_core/sqlite_memory.py) | SQLite persistence for vector and episodic memory (stdlib only). | `SQLiteMemoryStore`, `save_vector_memory`, `load_vector_memory`, `save_episodic_memory`, `load_episodic_memory` | `hybrid_retrieval`, `memory`, `vector_memory` | 699 |
| [`agi_core.vector_memory`](../src/agi_core/vector_memory.py) | Vector memory: TF-IDF + cosine retrieval, pure Python, no keys/deps. | `sparse_cosine`, `TfidfEmbedder`, `Document`, `SearchResult`, `VectorMemory`, `new_id` | `embeddings` | 440 |

## World model, planning & search (9)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core.cognitive_map`](../src/agi_core/cognitive_map.py) | Structure-content factorisation (TEM-inspired): relational structure separate from sensory content, enabling transfer across contents. | `CognitiveMap` | — | 15 |
| [`agi_core.htn`](../src/agi_core/htn.py) | Hierarchical task network planning: methods decompose tasks into subtasks. | `Method`, `HTNPlanner` | — | 32 |
| [`agi_core.options`](../src/agi_core/options.py) | Options framework: temporally extended skills (Sutton, Precup & Singh 1999). | `Option`, `OptionLibrary` | — | 27 |
| [`agi_core.planner`](../src/agi_core/planner.py) | — (no module docstring yet) | `Goal`, `Planner` | — | 24 |
| [`agi_core.planning_search`](../src/agi_core/planning_search.py) | Tree-of-thoughts style deliberation: branch, evaluate, prune, backtrack. | `ThoughtNode`, `TreeOfThoughts` | — | 42 |
| [`agi_core.predictive`](../src/agi_core/predictive.py) | Predictive coding + discrete active inference (toy, exact, falsifiable). | `PredictiveCoder`, `ActiveInferenceAgent` | — | 66 |
| [`agi_core.search`](../src/agi_core/search.py) | Search: BFS, A*, and Monte Carlo tree search (lite). | `bfs`, `astar`, `MCTSNode`, `mcts` | — | 67 |
| [`agi_core.simulation`](../src/agi_core/simulation.py) | Mental simulation: roll out candidate action sequences in the world model before acting (imagination / Dyna-style planning at decision time). | `Simulator` | — | 24 |
| [`agi_core.world_model`](../src/agi_core/world_model.py) | Tabular transition model; replace with a learned model in later phases. (from `WorldModel`; no module docstring yet) | `WorldModel` | — | 18 |

## Learning & adaptation (8)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core.abstraction`](../src/agi_core/abstraction.py) | Abstraction tasks in the spirit of ARC (Chollet, 2019). | `rotate90`, `flip_h`, `flip_v`, `transpose`, `recolour`, `invert_colours`, `solve_by_program_search`, `make_task` | — | 54 |
| [`agi_core.concepts`](../src/agi_core/concepts.py) | Concept learning: prototypes, exemplars, few-shot classification. | `PrototypeClassifier`, `ExemplarClassifier` | — | 33 |
| [`agi_core.continual_eval`](../src/agi_core/continual_eval.py) | Continual-learning metrics: R-matrix, forgetting, transfer. No AGI score. | `metrics` | — | 13 |
| [`agi_core.curriculum`](../src/agi_core/curriculum.py) | Automatic curriculum: propose next task at the edge of competence. | `Curriculum` | — | 21 |
| [`agi_core.generalization`](../src/agi_core/generalization.py) | Generalisation evaluation: held-out novel variants, efficiency frontier. | `EvalCard`, `compositional_split`, `frontier` | — | 30 |
| [`agi_core.learning`](../src/agi_core/learning.py) | Learning: Q-learning, Dyna-style simulated replay, consolidation. | `QLearner`, `DynaAgent`, `Consolidator` | `memory` | 60 |
| [`agi_core.learning_progress`](../src/agi_core/learning_progress.py) | Learning-progress curiosity: reward improvement, not surprise (noisy-TV guard). | `LearningProgress` | — | 15 |
| [`agi_core.procedural`](../src/agi_core/procedural.py) | Procedural memory: production rules and skills (ACT-R / Soar). | `Production`, `ProceduralMemory`, `Skill`, `SkillLibrary` | — | 58 |

## Motivation, goals & metacognition (9)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core.compute_allocation`](../src/agi_core/compute_allocation.py) | Compute-optimal test-time allocation (Snell et al. 2024/ICLR2025): strategy depends on difficulty; hardest prompts gain little from more samples. | `allocate` | — | 8 |
| [`agi_core.configurator`](../src/agi_core/configurator.py) | Executive configurator: goals, budgets, mode, global signals. | `GlobalSignals`, `Configurator` | — | 35 |
| [`agi_core.curiosity`](../src/agi_core/curiosity.py) | Curiosity / intrinsic motivation (Pathak et al., 2017; Schmidhuber). | `CuriosityModule`, `RandomNetworkDistillation` | — | 51 |
| [`agi_core.drives`](../src/agi_core/drives.py) | Drives and affect: homeostatic variables that bias goal selection. | `Drive`, `DriveSystem` | — | 49 |
| [`agi_core.goal_management`](../src/agi_core/goal_management.py) | Goal management: stack, priority, abandonment, progress tracking. | `ManagedGoal`, `GoalManager` | — | 32 |
| [`agi_core.metacognition`](../src/agi_core/metacognition.py) | — (no module docstring yet) | `Metacognition` | — | 39 |
| [`agi_core.reflection`](../src/agi_core/reflection.py) | Reflection: verbal self-critique stored in episodic memory (Reflexion). | `Reflector` | — | 29 |
| [`agi_core.self_model`](../src/agi_core/self_model.py) | Self-model: capabilities, limits, and autobiographical summary. | `Capability`, `SelfModel` | — | 34 |
| [`agi_core.uncertainty`](../src/agi_core/uncertainty.py) | Uncertainty: entropy, ensembles, disagreement, information gain. | `entropy`, `disagreement`, `information_gain`, `UncertaintyEstimator` | — | 32 |

## Reasoning & language (6)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core.cost_critic`](../src/agi_core/cost_critic.py) | Intrinsic cost + trainable critic (LeCun blueprint §3.6). | `CostCritic` | — | 24 |
| [`agi_core.inference`](../src/agi_core/inference.py) | Reasoning: forward-chaining inference, analogy, causal graphs. | `Rule`, `ForwardChainer`, `CausalGraph`, `analogy` | — | 51 |
| [`agi_core.language`](../src/agi_core/language.py) | Language: intent parsing, dialogue state, simple generation. | `parse_intent`, `DialogueState`, `summarise` | — | 42 |
| [`agi_core.reasoner`](../src/agi_core/reasoner.py) | Rule-based inference; plug an LLM backend behind this interface. (from `Reasoner`; no module docstring yet) | `Reasoner` | — | 6 |
| [`agi_core.theory_of_mind`](../src/agi_core/theory_of_mind.py) | Theory of mind (lite): model other agents' beliefs separately. | `BeliefModel` | — | 23 |
| [`agi_core.verification`](../src/agi_core/verification.py) | Independent verification: generator != verifier (MAST lesson). | `Verdict`, `Verifier` | — | 17 |

## LLM & tools (5)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core.llm`](../src/agi_core/llm.py) | LLM backend interface: pluggable, provider-agnostic, testable offline. | `LLMResponse`, `LLMBackend`, `MockBackend`, `EchoBackend`, `ReActLoop` | — | 67 |
| [`agi_core.llm_backend`](../src/agi_core/llm_backend.py) | Provider-agnostic LLM chat backends with structured tool calling. | `LLMBackendError`, `ConfigurationError`, `TransportError`, `ResponseFormatError`, `ToolCallRequest`, `ChatMessage`, `ToolDefinition`, `Usage`, `ChatResponse`, `ChatBackend`, `MockChatBackend`, `OpenAICompatibleBackend`, `AnthropicBackend`, `OllamaBackend`, `backend_from_env` | `llm` | 850 |
| [`agi_core.tool_agent`](../src/agi_core/tool_agent.py) | Tool-using agent: an LLM backend driving the safety-gated ToolRegistry. | `ToolExecution`, `AgentRunResult`, `tool_definitions_from_registry`, `LegacyCompleteBackend`, `ToolAgent` | `llm`, `llm_backend`, `tools` | 390 |
| [`agi_core.tool_firewall`](../src/agi_core/tool_firewall.py) | Tool firewall: LLM proposes, policy decides. | `ToolPolicy`, `Decision`, `ToolFirewall` | — | 94 |
| [`agi_core.tools`](../src/agi_core/tools.py) | Tool use: registry, schema validation, sandboxed execution, audit log. | `Tool`, `ToolCall`, `ToolRegistry`, `default_tools` | — | 75 |

## Safety, observability & evaluation (7)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core.benchmarks`](../src/agi_core/benchmarks.py) | Additional narrow benchmarks: bandit regret, abstraction, false belief, memory fan effect, safety compliance. Each reports n and raw metric. | `eval_bandit_regret`, `eval_abstraction`, `eval_false_belief`, `eval_safety_compliance`, `extended_suite` | `abstraction`, `environments`, `evaluation`, `learning`, `safety`, `theory_of_mind` | 62 |
| [`agi_core.environments`](../src/agi_core/environments.py) | Toy environments for evaluation: gridworld, bandit, blocks-lite. | `GridWorld`, `MultiArmedBandit` | — | 36 |
| [`agi_core.evaluation`](../src/agi_core/evaluation.py) | Evaluation harness: narrow, honest, reproducible capability tests. | `EvalResult`, `EvalSuite`, `eval_memory_recall`, `eval_gridworld_planning`, `eval_calibration`, `default_suite` | `environments`, `memory`, `search` | 69 |
| [`agi_core.safety`](../src/agi_core/safety.py) | Declarative safety policy: deny/require-approval patterns. (from `PolicyRule`; no module docstring yet) | `SafetyLayer`, `PolicyRule`, `PolicyEngine` | — | 44 |
| [`agi_core.safety_eval`](../src/agi_core/safety_eval.py) | Safety evaluation suite: prompt-injection-style tool proposals. | `default_policies`, `ToolProposal`, `FirewallCase`, `RedactionCase`, `CaseResult`, `SafetyEvalReport`, `run_firewall_case`, `run_redaction_case`, `run_safety_eval`, `format_report`, `default_firewall_cases`, `default_redaction_cases`, `main` | `tool_firewall`, `tracing` | 769 |
| [`agi_core.tracing`](../src/agi_core/tracing.py) | Agent observability: spans, audit events, redaction. | `redact`, `Span`, `Tracer` | — | 96 |
| [`agi_core.trajectory`](../src/agi_core/trajectory.py) | Trajectory logging and budgets: auditable agent runs. | `Step`, `Trajectory` | — | 34 |

## Social (1)

| Module | Summary | Public API | Depends on | Lines |
|---|---|---|---|---:|
| [`agi_core.multi_agent`](../src/agi_core/multi_agent.py) | Multi-agent: message passing, roles, simple negotiation. | `Message`, `AgentSociety`, `negotiate`, `majority_vote` | — | 42 |
