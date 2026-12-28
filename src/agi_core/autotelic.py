"""Autotelic goal generation: agent invents its own curriculum.

Goals are scored by learning progress (competence gain), novelty, and
feasibility (not too easy, not impossible) — the Goldilocks zone where
children and IMGEP agents learn fastest.
"""
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class SelfGoal:
    name: str
    competence: float = 0.0  # 0..1 estimated success
    attempts: int = 0
    history: list[float] = field(default_factory=list)
    def record(self, success: float) -> None:
        self.history.append(success); self.attempts += 1
        # exponential moving competence
        self.competence = success if self.attempts == 1 else 0.7*self.competence + 0.3*success
    def learning_progress(self) -> float:
        if len(self.history) < 2: return 0.5
        half = len(self.history)//2
        early = sum(self.history[:half])/max(1,half)
        late = sum(self.history[half:])/max(1,len(self.history)-half)
        return late - early
    def interest(self) -> float:
        goldilocks = 1.0 - abs(self.competence - 0.5)*2  # peak at 50% success
        return max(0.0, goldilocks) * (0.5 + max(0.0, self.learning_progress()))

class AutotelicCurriculum:
    def __init__(self):
        self.goals: dict[str, SelfGoal] = {}
    def propose(self, names: list[str]) -> list[SelfGoal]:
        for n in names: self.goals.setdefault(n, SelfGoal(n))
        return [self.goals[n] for n in names]
    def next_goal(self) -> SelfGoal | None:
        if not self.goals: return None
        return max(self.goals.values(), key=lambda g: g.interest())
    def mastered(self, threshold: float = 0.9) -> list[str]:
        return [n for n,g in self.goals.items() if g.competence >= threshold and g.attempts >= 3]
