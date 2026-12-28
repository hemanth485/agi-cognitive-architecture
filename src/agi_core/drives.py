"""Drives and affect: homeostatic variables that bias goal selection.

A deliberately simple, inspectable stand-in for interoception/affect:
needs decay over time, satisfaction restores them, and the most urgent
unmet need proposes a goal. Valence/arousal summarise recent outcomes.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Drive:
    name: str
    level: float = 1.0          # 1 = satisfied, 0 = depleted
    decay: float = 0.01
    importance: float = 1.0
    @property
    def urgency(self) -> float:
        return (1.0 - self.level) * self.importance
    def tick(self, steps: int = 1) -> None:
        self.level = max(0.0, self.level - self.decay * steps)
    def satisfy(self, amount: float) -> None:
        self.level = min(1.0, self.level + amount)

class DriveSystem:
    def __init__(self):
        self.drives = {
            "energy": Drive("energy", decay=0.02, importance=1.0),
            "knowledge": Drive("knowledge", decay=0.03, importance=0.8),
            "social": Drive("social", decay=0.015, importance=0.6),
            "safety": Drive("safety", decay=0.005, importance=1.2),
            "achievement": Drive("achievement", decay=0.025, importance=0.9),
        }
        self.valence = 0.0   # -1 negative .. +1 positive
        self.arousal = 0.5   # 0 calm .. 1 activated
    def tick(self, steps: int = 1) -> None:
        for d in self.drives.values(): d.tick(steps)
        self.valence *= 0.95
    def most_urgent(self) -> Drive:
        return max(self.drives.values(), key=lambda d: d.urgency)
    def propose_goal(self) -> str | None:
        d = self.most_urgent()
        if d.urgency < 0.25: return None
        return {"energy":"rest and recharge","knowledge":"learn something new",
                "social":"interact with another agent","safety":"check for threats",
                "achievement":"make progress on a goal"}[d.name]
    def register_outcome(self, reward: float) -> None:
        self.valence = max(-1.0, min(1.0, self.valence + reward * 0.3))
        self.arousal = max(0.0, min(1.0, 0.5 + abs(reward) * 0.4))
        if reward > 0: self.drives["achievement"].satisfy(0.2)
