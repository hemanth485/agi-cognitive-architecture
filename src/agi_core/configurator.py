"""Executive configurator: goals, budgets, mode, global signals.

Blueprint §3.1: value-of-control decides reactive vs deliberative.
"""
from dataclasses import dataclass, field

@dataclass
class GlobalSignals:
    learning_rate: float = 0.1
    exploration_temperature: float = 1.0
    discount: float = 0.99
    precision: float = 1.0

@dataclass
class Configurator:
    compute_budget: float = 100.0
    signals: GlobalSignals = field(default_factory=GlobalSignals)
    goal_stack: list[str] = field(default_factory=list)
    spent: float = 0.0
    def push_goal(self, goal: str) -> None: self.goal_stack.append(goal)
    def pop_goal(self) -> str | None: return self.goal_stack.pop() if self.goal_stack else None
    def current_goal(self) -> str | None: return self.goal_stack[-1] if self.goal_stack else None
    def mode(self, uncertainty: float, stakes: float) -> str:
        """Deliberate when uncertainty*stakes justifies compute cost."""
        if self.spent >= self.compute_budget: return "reactive"
        return "deliberative" if uncertainty * stakes > 0.25 else "reactive"
    def spend(self, cost: float) -> bool:
        if self.spent + cost > self.compute_budget: return False
        self.spent += cost; return True
    def adapt(self, prediction_error: float) -> None:
        # High error: explore more, learn faster, trust predictions less.
        e = max(0.0, min(1.0, prediction_error))
        self.signals.exploration_temperature = 0.5 + e
        self.signals.learning_rate = 0.05 + 0.2 * e
        self.signals.precision = 1.0 - 0.5 * e
