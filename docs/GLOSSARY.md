# Glossary

*Research scaffold, not achieved AGI. Terms as this project uses them —
several name small or toy implementations of much larger ideas in the
literature, and the "In this repo" column says where to check what is
actually implemented. Cited foundations: [RESEARCH.md](RESEARCH.md).
Questions: [FAQ.md](FAQ.md).*

| Term | What it means here | In this repo |
|---|---|---|
| **Ablation** | Removing or disabling one component (e.g. firewall off, BM25-only retrieval) and re-measuring, to see what that component actually contributes. | [ABLATIONS.md](ABLATIONS.md), `benchmarks/ablations.py` |
| **Activation** | ACT-R-style retrieval strength of a memory: base-level learning from past use plus spreading activation from context, with a fan effect penalising over-connected cues. | `activation.py` |
| **Agent** | A loop that perceives, decides, acts through tools, and learns, with each step traced. The repo composes agents at four scopes, from minimal to integrated. | `agent.py`, `integrated_agent.py`, [INTEGRATED_AGENT.md](INTEGRATED_AGENT.md) |
| **AGI** | Artificial general intelligence: the research question this scaffold is organised around. It is not a result claimed anywhere in this project. | [FAQ.md](FAQ.md), [AGI_BLUEPRINT.md](AGI_BLUEPRINT.md) |
| **Audit chain** | An append-only log where each entry hashes the previous one, so later edits to the record are detectable. | `tracing.py`, [OBSERVABILITY.md](OBSERVABILITY.md) |
| **BM25** | A lexical ranking function scoring documents by term frequency, inverse document frequency, and length normalisation. One half of hybrid retrieval. | `hybrid_retrieval.py` |
| **Chunking** | Soar's mechanism for compiling the result of a deliberated subgoal into a fast rule, so the same situation is handled directly next time. | `procedural.SkillLibrary` |
| **Cognitive architecture** | A fixed overall structure — memories, a decision cycle, learning in each memory — within which knowledge and skills are learned, as in ACT-R and Soar. | [ARCHITECTURE.md](ARCHITECTURE.md), [RESEARCH.md](RESEARCH.md) |
| **Cognitive cycle** | One logged pass of perceive → compete for the workspace → decide → act → learn. The serial heartbeat of the architecture. | `cognitive_cycle.py` |
| **Complementary learning systems (CLS)** | The idea that fast episodic storage and slow semantic integration are separate systems, linked by replay, avoiding catastrophic interference. | `consolidation.py`, `learning.Consolidator` |
| **Configurator** | The executive that sets the agent's mode and compute budget for a cycle (deliberate more, act fast, ask, abstain) based on uncertainty and stakes. | `configurator.py`, `compute_allocation.py` |
| **Consolidation** | Replaying stored episodes to extract semantic regularities and compiled skills, typically offline between cycles. | `consolidation.py` |
| **Cost critic** | A component that scores candidate plans by expected cost/risk so the planner can trade quality against compute and danger. | `cost_critic.py` |
| **Curiosity** | Intrinsic reward from forward-model prediction error and novelty, driving exploration where the agent's model is wrong or the state is new. | `curiosity.py`, `learning_progress.py` |
| **Dyna** | Model-based reinforcement learning that interleaves real experience with simulated replay from a learned world model to plan faster. | `learning.py`, `examples/gridworld_learner.py` |
| **Embedding** | A numeric vector representing text so similarity can be computed geometrically. Here the default is a transparent TF-IDF baseline, not a learned model. | `embeddings.py`, `vector_memory.py` |
| **Episodic memory** | Timestamped records of specific experiences, retrieved by similarity and recency. | `memory.py`, `memory_stream.py`, `sqlite_memory.py` |
| **Evaluation card** | A per-capability result record carrying the metric, sample size, and known limits — deliberately never averaged into one aggregate score. | `evaluation.py`, `generalization.py`, [benchmarks](../benchmarks/README.md) |
| **Firewall (tool firewall)** | Deterministic checks between a model proposing a tool call and the tool running: allowlist, risk ceiling, approval gates, budgets. Containment lives outside the model. | `tool_firewall.py`, [SAFETY_EVAL.md](SAFETY_EVAL.md) |
| **Generalisation** | Performance on held-out, novel variants of a task rather than the training instances; reported with efficiency, not just accuracy. | `generalization.py`, `continual_eval.py` |
| **Global workspace** | A capacity-limited shared stage: specialist processors compete, winners are broadcast to all modules (Global Workspace Theory's "ignition"). Access, not phenomenal experience — no more is claimed. | `attention.py`, `events.py`, `memory.WorkingMemory` |
| **HTN** | Hierarchical task network planning: decomposing a task into subtasks by methods until primitive actions remain. | `htn.py` |
| **Hybrid retrieval** | Combining vector (TF-IDF) and lexical (BM25) rankings so exact-term and similarity matches both surface. | `hybrid_retrieval.py`, [ABLATIONS.md](ABLATIONS.md) |
| **Impasse** | Soar's term for having no candidate action, or only blocked ones. Here it triggers deliberation/subgoals instead of a hallucinated action. | `cognitive_cycle.py`, [ARCHITECTURE.md](ARCHITECTURE.md) |
| **MCTS** | Monte Carlo tree search: planning by sampling simulated futures from the world model and backing up their values. | `search.py`, `planning_search.py` |
| **Metacognition** | Monitoring one's own confidence and competence to decide whether to act, explore, ask, or abstain. | `metacognition.py`, `uncertainty.py` |
| **Mock backend** | The default offline, deterministic stand-in for an LLM provider, so everything runs and tests with no API key or network. | `llm_backend.py`, [LLM_INTEGRATION.md](LLM_INTEGRATION.md) |
| **Option** | A temporally extended skill: an initiation condition, a policy, and a termination condition, usable as one step by a higher-level planner. | `options.py` |
| **Predictive processing** | Perception as top-down prediction plus bottom-up, precision-weighted prediction error. Implemented here as an exact toy generative model. | `predictive.py`, `perception.py` |
| **Procedural memory** | Knowledge of how to act: productions/rules with learned utility, and skills compiled from successful traces. | `procedural.py` |
| **RAG** | Retrieval-augmented generation: retrieve documents first, then answer with citations to what was retrieved. Citations make claims checkable, not true. | `rag.py`, `examples/rag_demo.py` |
| **Reflection** | Writing a verbal lesson from an episode's outcome and storing it for later retrieval (in the spirit of Reflexion). | `reflection.py` |
| **Research scaffold** | This project's honest self-description: clean interfaces and small implementations for comparing ideas, not a capability claim. | [README](../README.md), [RESEARCH.md](RESEARCH.md) |
| **Retrieval** | Finding relevant stored items for a cue, by activation, lexical match, vector similarity, or a hybrid of these. | `vector_memory.py`, `retrieval_metrics.py`, [PERFORMANCE.md](PERFORMANCE.md) |
| **Safety layer** | Deterministic risk scoring plus declarative deny/approve/allow policy rules wrapping learned/LLM components, with an audit log. | `safety.py`, `safety_eval.py` |
| **Semantic memory** | General facts (subject–predicate–object) with confidence and provenance, integrated slowly from episodes. | `memory.py`, `concepts.py` |
| **TF-IDF** | Term frequency–inverse document frequency: lexical weighting where rare terms count more. The transparent baseline behind vector memory here. | `vector_memory.py`, `embeddings.py` |
| **Theory of mind** | Modelling another agent's beliefs (including false beliefs) to predict its behaviour; probed by a small benchmark task. | `theory_of_mind.py` |
| **Tool registry** | The audited catalogue of callable tools, their schemas, and risk levels; the only route from a proposal to an effect. | `tools.py`, `tool_agent.py` |
| **Trace** | The structured record of one cycle or call — percepts, workspace winners, plan, risk score, impasses — making decisions inspectable after the fact. | `tracing.py`, `trajectory.py`, [OBSERVABILITY.md](OBSERVABILITY.md) |
| **Vector memory** | Storage and similarity search over TF-IDF vectors of documents/episodes. Lexical, offline, and inspectable by design. | `vector_memory.py`, [DASHBOARD.md](DASHBOARD.md) |
| **Working memory** | The capacity-limited workspace holding what is currently attended; contents compete and decay. | `memory.WorkingMemory`, `attention.py` |
| **World model** | A learned model predicting the consequences of actions, used for planning and Dyna-style simulated replay; its predictions are scored. | `world_model.py`, `simulation.py` |

New term worth defining? Add it alphabetically, keep the definition to
what this repo actually implements, and link the module or document
that proves it. The full module map is [MODULES.md](MODULES.md); the
document map is [INDEX.md](INDEX.md).
