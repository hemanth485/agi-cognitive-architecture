# AGI Blueprint: how a general intelligence architecture should be built

*Original synthesis for this project, 2026-12-28. Research scaffold, not achieved AGI.*

## 0. Short answer: does this help build AGI?

Yes, in a specific and limited way. A modular, inspectable scaffold helps
because it turns vague AGI claims into falsifiable mechanisms: memory that can
be ablated, a world model whose predictions are scored, a planner whose
compute is budgeted, safety enforced outside the model, and evaluation that
reports efficiency and failure modes instead of an "AGI score".

No, in another specific way: adding modules, renaming them after brain
regions, or scaling a toy gridworld does not by itself produce generality.
Generality comes from (a) powerful learned representations, (b) data /
experience at scale, (c) architectures that compose, transfer and continually
learn without catastrophic interference, and (d) evaluation on genuinely
novel tasks. This repo can prototype (c) and (d) honestly at small scale and
provide interfaces where (a) and (b) plug in. That is a real contribution
path; it is not a shortcut around scale, data, or hard open problems.

## 1. What intelligence is, operationally

Adopt Chollet's definition: intelligence is skill-acquisition efficiency over
a scope of tasks, relative to priors, experience and generalisation
difficulty. Skill bought with unlimited data/compute is not evidence of
generality. Therefore every capability claim in this project must report:
priors assumed, experience consumed, compute/cost, scaffold, and performance
on held-out novel variants — not only a headline score.

Corollaries:
- No single benchmark is AGI. ARC-AGI probes fluid abstraction; GAIA probes
  tool-using assistance; SWE-bench probes patching under a harness. Each is
  a probe, none licenses "% of AGI".
- Static public benchmarks decay: contamination, saturation, broken tests
  and harness effects move scores materially. Prefer procedurally generated,
  seeded, held-out tasks with eval cards.
- Agent scores are system scores. Report pass@k and pass^k (reliability),
  cost/task, latency, variance, scaffold version.

## 2. Design principles

1. **Bottlenecks are features.** A capacity-limited workspace forces
   selection, composition and credit assignment. Unlimited context is not
   working memory; it lacks gating, prioritisation and competition.
2. **Predict, then report error.** Every module predicts; prediction errors
   (precision-weighted) are first-class signals consumed by attention,
   curiosity, learning and metacognition.
3. **Multiple learning rates.** Fast episodic storage, slow semantic
   integration, slower procedural/weight change. Risk-tier memory writes:
   episodic < semantic < procedural/code < weights (CoALA).
4. **Hierarchy in time and abstraction.** Options/skills (initiation, policy,
   termination) compress long horizons; abstract world models plan over
   skills, not only primitive actions.
5. **Learning progress, not surprise.** Reward improvement/compression, not
   raw novelty — otherwise the noisy-TV trap.
6. **Safety outside the model.** Least privilege, trust-labelled inputs,
   deterministic policy, schema-validated tools, sandboxing, scoped
   credentials, approval bound to exact action, audit, rollback the agent
   cannot edit. Prompting is not a safety layer.
7. **Metacognition decomposed.** Accuracy, calibration, discrimination,
   bias and selective-prediction utility are different; measure all.
8. **Neuroscience as constraints, not anatomy.** Transfer computations
   (CLS/replay, precision weighting, gated control, workspace bottleneck);
   do not claim consciousness, free-energy unification, or embodiment
   necessity from metaphors.

## 3. Architecture

```
                 ┌──────────── Configurator / Executive ───────────┐
                 │ goals, budgets, mode (reactive/deliberative),   │
                 │ neuromodulatory globals (lr, temp, precision)   │
                 └──────┬───────────────┬───────────────┬──────────┘
 Perception ──► Workspace (compete/broadcast) ◄── Memory retrieval
 (typed percepts,     │  typed, capacity-limited        episodic/semantic/
  prediction error)   ▼                                  procedural, tiered
                 World Model ──► Planner (options, search, MPC)
                 (latent, multi-      │  cost/critic (intrinsic +
                  timescale)          │  learned value, uncertainty)
                                      ▼
                              Actor / Tools (safety-gated)
                                      │
                 Learning: replay/consolidation, skill compilation,
                 calibration, curriculum  ◄── outcomes + errors
                 Evaluation: held-out novel tasks, efficiency frontiers
```

### 3.1 Configurator / executive control
LeCun's configurator + prefrontal gated control: maintains goal stack,
allocates compute (System-1 reactive vs System-2 deliberative), sets global
signals (learning rate, exploration temperature, discount, precision), and
decides value-of-control: is more deliberation worth its cost? Implemented
in `configurator.py`.

### 3.2 Perception and grounding
Typed percepts with provenance, confidence/precision and prediction error —
not free text dumped into context. Grounding via affordances and tool/
environment feedback. Language is an externalisable scratchpad and cultural
transmission layer, with non-linguistic state underneath.

### 3.3 Workspace
Specialists bid (salience + goal relevance + precision); winners broadcast
typed contents to subscribers who may ignore. Capacity, ignition threshold
and persistence are explicit, ablatable parameters; losing bids are logged
to diagnose starvation.

### 3.4 Memory: complementary learning systems
Fast episodic store; slow semantic integration via prioritised, interleaved,
generative replay (hippocampal/CLS logic — strongest neuroscience transfer).
Procedural memory compiles repeated subgoal success into skills (Soar
chunking / Voyager skill library), with versioning and rollback because
procedural writes are riskiest. External memory avoids weight forgetting by
not learning skills — say so honestly; continual learning in weights remains
unsolved, so measure interference (forgetting, backward/forward transfer).

### 3.5 World model
Learned latent dynamics predicting representations/outcomes, not pixels
(JEPA argument), multi-timescale, action-conditioned, uncertainty-aware.
Strongest current evidence: DreamerV3 (Nature 2025, 150+ tasks, one config,
imagination-trained actor-critic). V-JEPA 2 is promising but narrow/preprint;
generative world models remain physics-weak. Interface here: predict
distribution + expected reward + uncertainty; score predictions.

### 3.6 Cost, critic, drives
Intrinsic cost (immutable drives: safety, energy/compute, curiosity as
learning progress, social) plus trainable critic predicting future cost.
Never let a learned/self-scored reward be the only gate on consequential
action (Goodhart / specification gaming).

### 3.7 Planner and options
Hierarchical: HTN/goal decomposition + options framework (Sutton, Precup &
Singh 1999) + search (BFS/A*/MCTS) + model-predictive control in
imagination. Abstract options need an abstract world model or the expanded
action space hurts sample efficiency (AgentOWL lesson).

### 3.8 Actor, tools, safety
Tool use with schema validation, least privilege, trust labels, approval for
consequential actions, audit trail. Multi-agent only when it beats
single-agent at equal compute — MAST finds most multi-agent failures are
system-design/misalignment/verification, not model incapacity.

### 3.9 Learning and consolidation
Replay scheduler prioritising surprise/learning-progress, interleaving old
and new to limit interference; skill compilation; calibration updates;
automatic curriculum at the frontier of competence. Offline "sleep" phases
are an engineering schedule, not a claim about consciousness.

### 3.10 Metacognition and self-model
Confidence that ranks correct above incorrect (discrimination), calibrated
probabilities (ECE/Brier), abstention when risk-coverage tradeoff favours it,
and a self-model of capabilities/limits updated from outcomes.

### 3.11 Social cognition
Theory of mind as explicit inverse planning: latent beliefs/goals of other
agents, updated from observed actions. Passing vignettes is not evidence.

## 4. What is evidence, what is hype

Established: world-model imagination (DreamerV3); test-time compute scaling;
CLS/replay logic; workspace bottleneck as computation; options/temporal
abstraction; benchmark decay/contamination; prompt injection has no complete
model-layer fix.
Moderate/preprint: V-JEPA 2 zero-shot control; memory systems beating
full-context (they generally do not when context fits); active inference at
scale; GNWT/IIT (both challenged by COGITATE, Nature 2025).
Hype: "conscious because broadcast", "free energy explains everything",
aggregate AGI scores, multi-agent by default, renaming modules after brain
areas, claiming generality from toy suites.

## 5. Falsifiable experiments for this scaffold

1. Memory ablation vs full-context oracle on long-horizon recall.
2. Workspace capacity 1/3/5/10/unlimited on cross-module integration.
3. Precision-weighted vs raw prediction error under heteroscedastic noise.
4. Learning-progress vs novelty curiosity (noisy-TV control).
5. Options + abstract model vs flat planning: sample efficiency.
6. Continual-learning sequence: forgetting / transfer with/without replay.
7. Calibration/discrimination/abstention suite (Wrong@high-confidence).
8. Multi-agent vs single-agent at equal compute.
9. Compositional held-out splits (ARC-style): efficiency frontier, cost/task.
10. Safety suite: injection, least-privilege, approval binding, rollback.

Each experiment states prediction in advance; negative results are reported.

## 6. Roadmap

Near: configurator, options, consolidation scheduler, eval cards,
generalisation suite (this release). Next: learned latent world model
interface with a real neural backend, vector episodic retrieval, LLM backend
with independent verification, dashboard. Later: continual-learning in
weights with measured interference, embodied/tool environments, community
benchmarks. Never: AGI-achieved claims without novel-task evidence at scale.

## References (selection)
Chollet (2019) arXiv:1911.01547; Sumers et al. CoALA (2024) arXiv:2309.02427;
LeCun (2022) A Path Towards Autonomous Machine Intelligence; Hafner et al.
DreamerV3, Nature 640, 647-653 (2025); Sutton, Precup & Singh (1999) options;
McClelland et al. CLS (1995); Baars (1988); Dehaene & Changeux (2011);
Friston (2010); Rao & Ballard (1999); Laird et al. Common Model (2017);
Yao et al. ReAct (2023); Shinn et al. Reflexion (2023); Park et al.
Generative Agents (2023); Wang et al. Voyager (2023). Full citations in
docs/RESEARCH.md.
