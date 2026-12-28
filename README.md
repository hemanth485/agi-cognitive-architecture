# AGI Cognitive Architecture

An open-source research framework for building modular, inspectable general-intelligence agents.

> This is a research scaffold, not a claim of achieved AGI. It provides clean interfaces for perception, memory, world modelling, planning, reasoning, learning, tool use, evaluation, and safety so experiments can be compared honestly.

## Architecture

```
Perception -> Working Memory -> World Model -> Planner -> Reasoner
     ^              |               |            |           |
     |              v               v            v           v
  Environment   Episodic Memory  Semantic Memory  Tools   Safety Layer
                         \________ Learning / Evaluation ________/
```

Core ideas, informed by cognitive architectures (ACT-R, Soar, Global Workspace Theory), predictive processing, model-based reinforcement learning, and modern LLM-agent systems:

- **Global workspace**: a bounded working memory that broadcasts salient information to specialist modules.
- **Three memory systems**: working, episodic (what happened), semantic (what is known), plus procedural skills.
- **World model**: predicts consequences of actions before execution.
- **Hierarchical planning**: goals decompose into subgoals; plans are checked against safety constraints.
- **Metacognition**: confidence estimation, uncertainty tracking, and self-evaluation.
- **Safety by construction**: action allowlists, risk scoring, human-approval gates for high-risk actions.
- **Evaluation harness**: task suites measuring generalisation, memory, planning, and calibration — not just benchmark scores.

## Quick start

```bash
python -m pip install -e .
python examples/run_agent.py
python -m pytest
```

## Layout

- `src/agi_core/` — core modules
- `docs/ARCHITECTURE.md` — design rationale and research references
- `docs/ROADMAP.md` — phased research roadmap
- `examples/` — runnable demos
- `tests/` — unit tests

## License
MIT
