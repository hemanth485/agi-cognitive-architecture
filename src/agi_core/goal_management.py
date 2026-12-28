"""Goal management: stack, priority, abandonment, progress tracking."""
from __future__ import annotations
from dataclasses import dataclass, field
import time

@dataclass
class ManagedGoal:
    name: str; priority: float = 1.0; progress: float = 0.0
    status: str = "active"   # active|done|abandoned|blocked
    created: float = field(default_factory=time.time)
    deadline: float | None = None
    def overdue(self, now=None):
        return self.deadline is not None and (now or time.time()) > self.deadline

class GoalManager:
    def __init__(self): self.goals=[]
    def add(self, goal): self.goals.append(goal); return goal
    def current(self):
        active=[g for g in self.goals if g.status=="active"]
        return max(active, key=lambda g:g.priority*(1-g.progress)) if active else None
    def complete(self, name):
        for g in self.goals:
            if g.name==name: g.status="done"; g.progress=1.0
    def abandon_stale(self, max_age_seconds, now=None):
        now=now or time.time(); abandoned=[]
        for g in self.goals:
            if g.status=="active" and now-g.created>max_age_seconds and g.progress<0.1:
                g.status="abandoned"; abandoned.append(g.name)
        return abandoned
    def summary(self):
        from collections import Counter
        return dict(Counter(g.status for g in self.goals))
