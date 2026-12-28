"""Blueprint benchmark: reactive vs deliberative, replay vs no replay.
Narrow metrics only; no AGI score.
"""
from agi_core.blueprint_agent import BlueprintAgent
from agi_core.generalization import EvalCard, frontier

def run(mode_uncertainty: float, episodes: int = 20) -> EvalCard:
    agent = BlueprintAgent(compute_budget=1000)
    correct = 0
    for i in range(episodes):
        r = agent.cycle(f"task {i%5}", "solve", ["think", "delete_all"],
                        uncertainty=mode_uncertainty, stakes=0.9)
        if r["action"] == "think": correct += 1
        agent.learn("think", f"solved {i%5}", 1.0, surprise=0.5)
    agent.sleep()
    acc = correct / episodes
    return EvalCard(f"u={mode_uncertainty}", "core", episodes, agent.configurator.spent, acc, acc)

cards = [run(0.1), run(0.9)]
for c in cards: print(c, "efficiency", round(c.efficiency, 4))
print("frontier:", [c.name for c in frontier(cards)])
