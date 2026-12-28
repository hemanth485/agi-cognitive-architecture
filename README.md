# AGI Cognitive Architecture

An open-source research framework for building modular, inspectable
general-intelligence agents.

> This is a research scaffold, not a claim of achieved AGI. It provides
> clean interfaces for perception, attention, memory, world modelling,
> planning, reasoning, learning, curiosity, tool use, multi-agent
> coordination, evaluation, and safety so experiments can be compared
> honestly. See [docs/RESEARCH.md](docs/RESEARCH.md) for cited
> foundations and honest limitations.

## Architecture

```
Perception -> Attention/Workspace -> Planner -> Reasoner -> Tools
     ^              |                    |           |          |
     |              v                    v           v          v
  Environment   Episodic Memory     World Model   Safety    Audit log
                    Semantic Memory  Procedural    Policy
                         \__ Learning / Reflection / Evaluation __/
```

Design sources: Common Model of Cognition (ACT-R/Soar), Global
Workspace Theory, predictive processing/active inference,
complementary learning systems, model-based RL (Dyna), curiosity
(Pathak et al.), and LLM-agent patterns (ReAct, Reflexion, Voyager,
CoALA). Full citations in [docs/RESEARCH.md](docs/RESEARCH.md).

## Quick start

```bash
python -m pip install -e .
agi-core demo          # one cognitive cycle, traced
agi-core eval          # baseline evaluation suite
agi-core modules       # list modules
python examples/gridworld_learner.py   # Dyna agent: 87 -> 8 steps
python examples/tool_agent_demo.py   # offline mock LLM + tools
python examples/rag_demo.py          # vector memory + cited RAG
python benchmarks/run_benchmarks.py  # reproducible results.md/json
python -m pytest
```

Dashboard: open `dashboard/index.html` locally (static, no CDN).
LLM providers are optional and key-free by default (mock backend);
see [docs/LLM_INTEGRATION.md](docs/LLM_INTEGRATION.md).

## Modules (`src/agi_core/`)

| Area | Modules |
|---|---|
| Perception & attention | `perception`, `attention`, `events` |
| Memory | `memory`, `activation`, `embeddings`, `persistence` |
| World & planning | `world_model`, `planner`, `htn`, `search` (BFS/A*/MCTS) |
| Learning | `learning` (Q/Dyna/consolidation), `procedural`, `curriculum` |
| Motivation | `drives`, `curiosity`, `goal_management`, `uncertainty` |
| Reasoning | `reasoner`, `inference`, `predictive`, `theory_of_mind` |
| Language & LLM | `language`, `llm` (backend interface + ReAct loop) |
| Action | `tools` (registry + safety + audit), `safety` (policy engine) |
| Social | `multi_agent`, `reflection` |
| Integration | `agent`, `cognitive_cycle`, `config`, `cli` |
| Evaluation | `evaluation`, `environments`, `metacognition` |

## Evaluation philosophy

Following Chollet (2019), we measure narrow capabilities with sample
sizes (memory recall, planning solve rate, calibration) and compute
**no aggregate "AGI score"**. Report where it fails.

## License
MIT


## AGI Blueprint (v0.4)

See [docs/AGI_BLUEPRINT.md](docs/AGI_BLUEPRINT.md) for the original design synthesis: configurator/executive, options, consolidation/replay, cost critic, and generalisation evaluation — with honest limits on what helps toward AGI vs hype. Run `python examples/blueprint_demo.py`.
