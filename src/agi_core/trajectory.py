"""Trajectory logging and budgets: auditable agent runs.

Every step records action, observation, cost and outcome separately.
Budgets (steps/tokens/time) and repeated-action detection bound
autonomy — a loop without progress is a failure mode to catch.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field

@dataclass
class Step:
    action: str; observation: str = ""; cost: float = 0.0
    ok: bool = True; timestamp: float = field(default_factory=time.time)

class Trajectory:
    def __init__(self, max_steps=50, max_cost=None):
        self.steps=[]; self.max_steps=max_steps; self.max_cost=max_cost
    def add(self, step: Step):
        self.steps.append(step); return step
    @property
    def total_cost(self): return sum(s.cost for s in self.steps)
    def budget_exhausted(self):
        if len(self.steps)>=self.max_steps: return True
        return self.max_cost is not None and self.total_cost>=self.max_cost
    def repeated_action(self, window=3):
        if len(self.steps)<window: return False
        recent=[s.action for s in self.steps[-window:]]
        return len(set(recent))==1
    def summary(self):
        return {"steps":len(self.steps),"cost":self.total_cost,
                "failures":sum(1 for s in self.steps if not s.ok),
                "budget_exhausted":self.budget_exhausted(),
                "looping":self.repeated_action()}
