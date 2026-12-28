"""Sleep-like prioritized replay + selective forgetting.

Offline consolidation: replay experiences prioritized by surprise x reward x
recency, extract general rules (state->best action), and decay stale
low-value memories. Falsifiable: replay agent retains old tasks better than
no-replay after sequential learning.
"""
from __future__ import annotations
import math, time
from dataclasses import dataclass, field

@dataclass
class Experience:
    state: str; action: str; reward: float; surprise: float = 0.5
    timestamp: float = field(default_factory=time.time); strength: float = 1.0

class DreamReplay:
    def __init__(self, capacity: int = 1000):
        self.buffer: list[Experience] = []; self.capacity = capacity
        self.rules: dict[str, tuple[str, float]] = {}
    def store(self, exp: Experience) -> None:
        self.buffer.append(exp)
        if len(self.buffer) > self.capacity:
            self.buffer.sort(key=lambda e: e.strength); self.buffer = self.buffer[-self.capacity:]
    def priority(self, exp: Experience, now: float | None = None) -> float:
        now = now or time.time()
        recency = math.exp(-max(0.0, now-exp.timestamp)/86400)
        return exp.surprise * (1+abs(exp.reward)) * (0.5+0.5*recency) * exp.strength
    def sleep(self, cycles: int = 50) -> dict:
        replayed = sorted(self.buffer, key=self.priority, reverse=True)[:cycles]
        for exp in replayed:
            current = self.rules.get(exp.state)
            if current is None or exp.reward > current[1]:
                self.rules[exp.state] = (exp.action, exp.reward)
            exp.strength = min(2.0, exp.strength + 0.1)
        # selective forgetting: decay unreplayed
        replay_ids = {id(e) for e in replayed}
        for exp in self.buffer:
            if id(exp) not in replay_ids: exp.strength *= 0.95
        return {"replayed": len(replayed), "rules_learned": len(self.rules)}
    def act(self, state: str) -> str | None:
        rule = self.rules.get(state)
        return rule[0] if rule else None
