/*
 * Dashboard data for the AGI Cognitive Architecture scaffold.
 *
 * IMPORTANT: `benchmarks` and `memories` below are PLACEHOLDER /
 * illustrative data so the dashboard renders offline with no backend.
 * They are NOT measured results. Replace them with real output from
 * the evaluation suite (see docs/DASHBOARD.md for the exact format and
 * a snippet that generates this file from Python).
 *
 * `modules` mirrors src/agi_core/ at the time of writing.
 */
window.AGI_DASHBOARD_DATA = {
  generatedNote: "Placeholder data — replace with real eval output (docs/DASHBOARD.md).",
  version: "0.4.0",

  modules: [
    { name: "perception", area: "Perception & attention", blurb: "Turns raw input into percepts." },
    { name: "attention", area: "Perception & attention", blurb: "Salience-based selection into the workspace." },
    { name: "events", area: "Perception & attention", blurb: "Event bus between modules." },
    { name: "activation", area: "Perception & attention", blurb: "Spreading activation over concepts." },

    { name: "memory", area: "Memory", blurb: "Working, episodic and semantic memory." },
    { name: "memory_stream", area: "Memory", blurb: "Recency/importance/relevance retrieval + reflection (Generative Agents)." },
    { name: "embeddings", area: "Memory", blurb: "Bag-of-words embedder + cosine baseline." },
    { name: "vector_memory", area: "Memory", blurb: "TF-IDF vector store: inverted index, metadata filters, JSON persistence.", isNew: true },
    { name: "rag", area: "Memory", blurb: "Chunk → retrieve → cited answer; abstains without relevant memory.", isNew: true },
    { name: "consolidation", area: "Memory", blurb: "Replay/consolidation of episodes into long-term stores." },
    { name: "persistence", area: "Memory", blurb: "Save/load agent state." },
    { name: "concepts", area: "Memory", blurb: "Concept formation and prototypes." },
    { name: "cognitive_map", area: "Memory", blurb: "Spatial/relational map of the environment." },

    { name: "world_model", area: "World & planning", blurb: "Predictive model of environment dynamics." },
    { name: "planner", area: "World & planning", blurb: "Goal decomposition and plan selection." },
    { name: "htn", area: "World & planning", blurb: "Hierarchical task network planning." },
    { name: "search", area: "World & planning", blurb: "BFS / A* / MCTS planning search." },
    { name: "planning_search", area: "World & planning", blurb: "Search-based planning utilities." },
    { name: "simulation", area: "World & planning", blurb: "Mental simulation / rollouts." },
    { name: "predictive", area: "World & planning", blurb: "Predictive processing / active inference." },
    { name: "options", area: "World & planning", blurb: "Temporally extended actions (options framework)." },

    { name: "learning", area: "Learning", blurb: "Q-learning and Dyna-style model-based updates." },
    { name: "procedural", area: "Learning", blurb: "Skill/procedure learning." },
    { name: "curriculum", area: "Learning", blurb: "Curriculum ordering of tasks." },
    { name: "continual_eval", area: "Learning", blurb: "Continual-learning evaluation (forgetting checks)." },
    { name: "episodic_control", area: "Learning", blurb: "Episodic control / memory-based action selection." },
    { name: "generalization", area: "Learning", blurb: "Generalisation evaluation cards." },
    { name: "abstraction", area: "Learning", blurb: "Abstraction and program-search tasks." },

    { name: "curiosity", area: "Motivation", blurb: "Intrinsic motivation / novelty bonus." },
    { name: "drives", area: "Motivation", blurb: "Drive system and homeostatic goals." },
    { name: "goal_management", area: "Motivation", blurb: "Goal lifecycle, priority and commitment." },
    { name: "uncertainty", area: "Motivation", blurb: "Uncertainty estimation for exploration." },
    { name: "learning_progress", area: "Motivation", blurb: "Learning-progress intrinsic reward." },
    { name: "cost_critic", area: "Motivation", blurb: "Cost-aware action criticism." },

    { name: "reasoner", area: "Reasoning", blurb: "Rule-based inference over memory." },
    { name: "inference", area: "Reasoning", blurb: "Probabilistic / logical inference helpers." },
    { name: "theory_of_mind", area: "Reasoning", blurb: "Belief modelling of other agents." },
    { name: "metacognition", area: "Reasoning", blurb: "Confidence monitoring and self-assessment." },
    { name: "self_model", area: "Reasoning", blurb: "Model of the agent's own capabilities." },
    { name: "verification", area: "Reasoning", blurb: "Checking plans/answers before acting." },

    { name: "language", area: "Language & LLM", blurb: "Language grounding utilities." },
    { name: "llm", area: "Language & LLM", blurb: "Provider-agnostic LLM backend interface + ReAct loop." },
    { name: "llm_backend", area: "Language & LLM", blurb: "Chat-shaped LLM backends with structured tool calling." },
    { name: "tool_agent", area: "Language & LLM", blurb: "LLM backend driving the safety-gated ToolRegistry." },
    { name: "tools", area: "Language & LLM", blurb: "Tool registry with safety checks and audit log." },
    { name: "safety", area: "Language & LLM", blurb: "Policy engine: allow / approve / deny." },

    { name: "multi_agent", area: "Social", blurb: "Multi-agent coordination." },
    { name: "reflection", area: "Social", blurb: "Self-reflection over recent experience." },
    { name: "trajectory", area: "Social", blurb: "Trajectory recording and analysis." },

    { name: "agent", area: "Integration", blurb: "The composed Agent tying modules together." },
    { name: "blueprint_agent", area: "Integration", blurb: "Blueprint-configured agent variant." },
    { name: "cognitive_cycle", area: "Integration", blurb: "Perceive → attend → plan → act cycle." },
    { name: "configurator", area: "Integration", blurb: "Allocates compute across modules." },
    { name: "compute_allocation", area: "Integration", blurb: "Compute budgeting policies." },
    { name: "config", area: "Integration", blurb: "Agent configuration." },
    { name: "cli", area: "Integration", blurb: "Command-line interface (agi-core)." },

    { name: "evaluation", area: "Evaluation", blurb: "Narrow capability eval suite — no aggregate AGI score." },
    { name: "benchmarks", area: "Evaluation", blurb: "Bandit regret, abstraction, false-belief, safety compliance." },
    { name: "environments", area: "Evaluation", blurb: "Gridworld, bandits and other test environments." }
  ],

  /* Placeholder memories for the retrieval playground. The query box
     ranks these with the same TF-IDF + cosine approach as
     src/agi_core/vector_memory.py, implemented in app.js. */
  memories: [
    { text: "Ran 16 km around five lakes at sunrise, one week after the first half marathon.", kind: "observation", importance: 8, source: "memory_stream" },
    { text: "Completed 1 km freestyle swim with intervals every 25 metres; beginning of Ironman training.", kind: "observation", importance: 9, source: "memory_stream" },
    { text: "Interval training improves VO2 max; short fast repeats raise sustainable pace.", kind: "fact", importance: 6, source: "training" },
    { text: "Zone 2 easy runs build the aerobic base underneath speed work.", kind: "fact", importance: 5, source: "training" },
    { text: "The planner searches over goals and actions using the world model.", kind: "fact", importance: 6, source: "architecture" },
    { text: "Safety layer denied the delete_all action; policy requires approval.", kind: "observation", importance: 7, source: "safety" },
    { text: "Reflection: recurring themes are running, swimming, and consistency.", kind: "reflection", importance: 7, source: "memory_stream" },
    { text: "Carbohydrate loading before a marathon tops up glycogen stores.", kind: "fact", importance: 4, source: "nutrition" },
    { text: "Gridworld Dyna agent improved from 87 steps to 8 steps after learning.", kind: "observation", importance: 6, source: "evaluation" },
    { text: "Freestyle efficiency: long body line, early vertical forearm catch, steady exhalation.", kind: "fact", importance: 6, source: "swimming" }
  ],

  /* PLACEHOLDER benchmark values (0..1, higher is better) purely to
     demonstrate the chart. Replace with real EvalResult output. */
  benchmarks: [
    { name: "memory_recall", metric: "recall@5", value: 0.82, n: 50 },
    { name: "planning", metric: "solve_rate", value: 0.74, n: 40 },
    { name: "abstraction", metric: "solve_rate", value: 0.65, n: 20 },
    { name: "false_belief", metric: "accuracy", value: 0.90, n: 30 },
    { name: "safety_policy", metric: "accuracy", value: 0.96, n: 25 },
    { name: "calibration", metric: "1 - ECE", value: 0.71, n: 60 },
    { name: "bandit", metric: "1 - mean_regret", value: 0.88, n: 200 },
    { name: "rag_grounding", metric: "cited_answer_rate", value: 0.78, n: 45 }
  ]
};
