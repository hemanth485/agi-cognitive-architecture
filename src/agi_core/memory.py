from __future__ import annotations
import time, math
from dataclasses import dataclass, field

@dataclass
class Percept:
    content: str
    salience: float = 0.5
    timestamp: float = field(default_factory=time.time)

class WorkingMemory:
    """Capacity-limited global workspace."""
    def __init__(self, capacity: int = 7):
        self.capacity = capacity
        self.items: list[Percept] = []
    def add(self, percept: Percept) -> None:
        self.items.append(percept)
        self.items.sort(key=lambda p: p.salience, reverse=True)
        self.items = self.items[: self.capacity]
    def broadcast(self) -> list[str]:
        return [p.content for p in self.items]

@dataclass
class Episode:
    observation: str
    action: str
    outcome: str
    reward: float
    timestamp: float = field(default_factory=time.time)

class EpisodicMemory:
    def __init__(self):
        self.episodes: list[Episode] = []
    def record(self, ep: Episode) -> None:
        self.episodes.append(ep)
    def retrieve(self, query: str, k: int = 5) -> list[Episode]:
        q = set(query.lower().split())
        def score(ep: Episode) -> float:
            words = set((ep.observation + " " + ep.action + " " + ep.outcome).lower().split())
            overlap = len(q & words) / max(1, len(q))
            recency = 1.0 / (1.0 + max(0.0, time.time() - ep.timestamp) / 86400)
            return overlap * 0.8 + recency * 0.2
        return sorted(self.episodes, key=score, reverse=True)[:k]

@dataclass
class Fact:
    subject: str; predicate: str; obj: str; confidence: float = 1.0; source: str = "observation"

class SemanticMemory:
    def __init__(self):
        self.facts: list[Fact] = []
    def add(self, fact: Fact) -> None:
        for f in self.facts:
            if (f.subject, f.predicate, f.obj) == (fact.subject, fact.predicate, fact.obj):
                f.confidence = min(1.0, f.confidence + 0.1); return
        self.facts.append(fact)
    def query(self, subject: str | None = None, predicate: str | None = None) -> list[Fact]:
        return [f for f in self.facts if (subject is None or f.subject == subject) and (predicate is None or f.predicate == predicate)]
