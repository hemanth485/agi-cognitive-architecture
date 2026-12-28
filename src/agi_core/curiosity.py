"""Curiosity / intrinsic motivation (Pathak et al., 2017; Schmidhuber).

Intrinsic reward = prediction error of the agent's own forward model,
plus a count-based novelty bonus that decays with familiarity.
"""
from __future__ import annotations
import math
from collections import Counter

class CuriosityModule:
    def __init__(self, novelty_weight: float = 1.0, error_weight: float = 1.0):
        self.visits: Counter = Counter()
        self.novelty_weight = novelty_weight
        self.error_weight = error_weight
    def novelty(self, state: str) -> float:
        return self.novelty_weight / math.sqrt(1 + self.visits[state])
    def intrinsic_reward(self, state: str, predicted: str | None,
                         actual: str | None) -> float:
        self.visits[state] += 1
        err = 0.0
        if predicted is not None and actual is not None:
            err = 0.0 if predicted == actual else 1.0
        return self.novelty(state) + self.error_weight * err
    def most_curious(self, states: list[str]) -> str | None:
        return min(states, key=lambda s: self.visits[s]) if states else None
    def learning_progress(self, errors: list[float], window: int = 5) -> float:
        """Schmidhuber-style: improvement in prediction error over time."""
        if len(errors) < 2 * window: return 0.0
        old = sum(errors[-2*window:-window]) / window
        new = sum(errors[-window:]) / window
        return old - new
