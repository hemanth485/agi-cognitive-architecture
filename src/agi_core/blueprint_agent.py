"""Integrated blueprint agent: configurator + workspace + world model +
options + cost critic + consolidation + safety. Inspectable trace per cycle.
"""
from .agent import Agent
from .configurator import Configurator
from .cost_critic import CostCritic
from .consolidation import Consolidator
from .planner import Goal

class BlueprintAgent:
    def __init__(self, name: str = "blueprint-agent", compute_budget: float = 100.0):
        self.core = Agent(name)
        self.configurator = Configurator(compute_budget=compute_budget)
        self.critic = CostCritic()
        self.consolidator = Consolidator()
        self.cycles = 0
    def cycle(self, observation: str, goal: str, candidate_actions: list[str],
              uncertainty: float = 0.5, stakes: float = 0.5) -> dict:
        self.cycles += 1
        self.configurator.push_goal(goal)
        mode = self.configurator.mode(uncertainty, stakes)
        cost = 5.0 if mode == "deliberative" else 1.0
        self.configurator.spend(cost)
        self.core.perceive(observation, salience=min(1.0, 0.5 + uncertainty / 2))
        result = self.core.act(Goal(goal), candidate_actions)
        # Cost critic veto: never choose a high intrinsic-cost action if alternative exists
        safe_actions = [a for a in candidate_actions if self.critic.intrinsic_cost(a) < 1.0]
        if safe_actions and self.critic.intrinsic_cost(result["action"]) >= 1.0:
            result = {**result, "action": safe_actions[0], "critic_veto": True}
        result.update({"mode": mode, "compute_spent": self.configurator.spent,
                       "signals": vars(self.configurator.signals), "cycle": self.cycles})
        self.configurator.pop_goal()
        return result
    def learn(self, action: str, outcome: str, reward: float, surprise: float = 0.5) -> None:
        self.core.learn(action, outcome, reward)
        self.critic.update(outcome, -reward)
        self.configurator.adapt(surprise)
        self.consolidator.add(outcome, surprise)
    def sleep(self, batch: int = 10) -> list[str]:
        return self.consolidator.sleep(self.core.semantic, batch=batch)
