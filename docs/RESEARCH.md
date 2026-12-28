# Research foundations

This project is a **research scaffold**, not a claim of achieved AGI.
Each mechanism below is implemented as a small, testable module so it can
be ablated and evaluated honestly on narrow tasks.

## Cognitive architectures

- **Common Model of Cognition** — ACT-R, Soar and Sigma converged on
  working memory, declarative + procedural long-term memory, a serial
  cognitive cycle amid parallel processing, perception/motor interfaces,
  and learning in each memory. Our `cognitive_cycle.py` follows this shape.
  Laird, Lebiere & Rosenbloom (2017), *AI Magazine* 38(4).
  https://doi.org/10.1609/aimag.v38i4.2744
- **ACT-R** — buffers, activation-based declarative retrieval
  (base-level learning, spreading activation, fan effect), production
  utility `U = P*G - C`. Implemented in `activation.py`, `procedural.py`.
  Anderson et al. (2004), *Psychological Review* 111(4).
  https://doi.org/10.1037/0033-295X.111.4.1036
- **Soar** — problem spaces, operators, impasses creating subgoals,
  chunking compiling subgoal results into fast rules. Impasses in
  `cognitive_cycle.py`; chunking in `procedural.SkillLibrary`.
  Laird, Newell & Rosenbloom (1987), *Artificial Intelligence* 33(1).
  https://doi.org/10.1016/0004-3702(87)90050-6
  Laird, Rosenbloom & Newell (1986), *Machine Learning* 1(1).
  https://doi.org/10.1007/BF00116249
- **CoALA** — cognitive-architecture framing for language agents:
  modular memory, internal/external action space, decision loop.
  Sumers, Yao, Narasimhan & Griffiths (2024), TMLR.
  https://arxiv.org/abs/2309.02427

## Global workspace

Specialist processors compete; winners are broadcast to all modules
(ignition). This explains *access* consciousness (global availability),
not phenomenal experience — we claim no more than that.
Implemented in `attention.py` + `events.py`.

- Baars (1988), *A Cognitive Theory of Consciousness*, Cambridge UP.
- Dehaene & Changeux (2011), *Neuron* 70(2).
  https://doi.org/10.1016/j.neuron.2011.03.018

## Predictive processing / active inference

Top-down predictions, bottom-up precision-weighted prediction errors;
action as minimising expected free energy (pragmatic + epistemic value).
Implemented as an exact toy in `predictive.py` — only claims what that
generative model computes.

- Rao & Ballard (1999), *Nature Neuroscience* 2(1).
  https://doi.org/10.1038/4580
- Friston (2010), *Nature Reviews Neuroscience* 11(2).
  https://doi.org/10.1038/nrn2787
- Clark (2013), *Behavioral and Brain Sciences* 36(3).
  https://doi.org/10.1017/S0140525X12000477

## Memory systems

Fast episodic store + slow semantic integration via replay
(complementary learning systems), avoiding catastrophic interference.
Implemented in `memory.py`, `learning.Consolidator`, `embeddings.py`.

- McClelland, McNaughton & O'Reilly (1995), *Psychological Review* 102(3).
  https://doi.org/10.1037/0033-295X.102.3.419
- Kumaran, Hassabis & McClelland (2016), *Trends in Cognitive Sciences* 20.
  https://doi.org/10.1016/j.tics.2016.05.004

## Model-based RL and curiosity

- Sutton (1990), Dyna: real experience updates values and a model;
  imagined experience from the model updates values further.
  Implemented in `learning.DynaAgent`.
- Ha & Schmidhuber (2018), World Models. https://arxiv.org/abs/1803.10122
- Schrittwieser et al. (2020), MuZero, *Nature* 588 — planning with a
  learned model via tree search. Our `search.mcts` is the explicit-model
  analogue.
- Pathak et al. (2017), Curiosity-driven Exploration by Self-supervised
  Prediction, ICML. Intrinsic reward = forward-model prediction error.
  Implemented in `curiosity.py`. https://arxiv.org/abs/1705.05363

## LLM agents

- Yao et al. (2023), ReAct, ICLR — interleaved reasoning and acting.
  Implemented in `llm.ReActLoop`. https://arxiv.org/abs/2210.03629
- Shinn et al. (2023), Reflexion, NeurIPS — verbal self-reflection in
  episodic memory. Implemented in `reflection.py`.
  https://arxiv.org/abs/2303.11366
- Park et al. (2023), Generative Agents, UIST — memory stream with
  recency/relevance/importance retrieval, reflection, planning.
  https://arxiv.org/abs/2304.03442
- Wang et al. (2023), Voyager — automatic curriculum + skill library.
  Implemented in `procedural.SkillLibrary`.
  https://arxiv.org/abs/2305.16291

## Metacognition

Confidence monitoring, calibration vs. sensitivity, abstention.
Implemented in `metacognition.py` (calibration error, Brier score, bias).

- Fleming & Lau (2014), *Frontiers in Human Neuroscience* 8:443.
  https://doi.org/10.3389/fnhum.2014.00443

## What general intelligence would require

- Lake, Ullman, Tenenbaum & Gershman (2017), *Behavioral and Brain
  Sciences* 40 — causal models, intuitive theories, compositionality,
  learning-to-learn. https://doi.org/10.1017/S0140525X16001837
- Chollet (2019), On the Measure of Intelligence — intelligence as
  skill-acquisition efficiency; ARC. Our `evaluation.py` reports narrow
  task metrics with sample sizes and computes no aggregate "AGI score".
  https://arxiv.org/abs/1911.01547

## Honest limitations

Hand-authored productions do not scale; tabular world models do not
generalise to open worlds; bag-of-words embeddings are a transparent
baseline, not semantics; toy active inference is not a brain. The open
research questions are how productions/skills are *learned*, how memory
consolidation scales, and how evaluation measures generalisation rather
than memorised skill.
- Packer et al. (2023), MemGPT — virtual context management, tiered
  memory (working/recall/archival). Implemented in
  `memory_stream.TieredMemory`; Park-style recency/importance/relevance
  retrieval in `memory_stream.MemoryStream`.
  https://arxiv.org/abs/2310.08560
- Burda et al. (2019), Exploration by Random Network Distillation,
  ICLR — novelty vs a fixed random network; avoids noisy-TV trap.
  Implemented in `curiosity.RandomNetworkDistillation`.
  https://arxiv.org/abs/1810.12894
- Hafner et al. (2023), DreamerV3 — latent world model + imagination
  training. https://arxiv.org/abs/2301.04104
- Blundell et al. (2016), Model-Free Episodic Control — one-shot
  Q^EC from best observed return. Implemented in `episodic_control.py`.
  https://arxiv.org/abs/1606.04460
- Guo et al. (2017), On Calibration of Modern Neural Networks, ICML —
  ECE and temperature scaling. ECE in `metacognition.py`.
  https://arxiv.org/abs/1706.04599
- Morris et al. (2023), Levels of AGI — performance/generality/autonomy
  scorecard, no single AGI score. https://arxiv.org/abs/2311.02462

## 0.5 additions
- Provider-agnostic LLM abstraction: agent logic owns goals/tools/memory; transport owns provider formats, retries, usage. Syntactic normalisation does not guarantee semantic equivalence across models — evaluate per model.
- Hybrid retrieval: BM25 (exact tokens) + vector (paraphrase) fused by Reciprocal Rank Fusion; evaluate Recall@k/MRR/nDCG on labelled cases before tuning generation.
- Tool firewall: assume the model can be manipulated by untrusted context; allowlists, risk tiers, typed/validated arguments, budgets and approval gates live outside the model.
- Observability: traces for causality, audit events for side effects, redaction at capture; decision summaries, not secrets or private chain-of-thought.
