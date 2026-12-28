"""Attention: competition for the global workspace (Baars; Dehaene).

Specialist modules bid for broadcast; the highest-scoring contents win
(ignition) and become available to all other modules.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Bid:
    source: str
    content: str
    salience: float
    relevance: float = 0.5
    novelty: float = 0.5
    @property
    def score(self) -> float:
        return 0.5*self.salience + 0.3*self.relevance + 0.2*self.novelty

class AttentionMechanism:
    def __init__(self, workspace_capacity: int = 3, ignition_threshold: float = 0.35):
        self.capacity = workspace_capacity
        self.threshold = ignition_threshold
        self.history: list[list[Bid]] = []
    def compete(self, bids: list[Bid]) -> list[Bid]:
        winners = [b for b in sorted(bids, key=lambda x: -x.score)
                   if b.score >= self.threshold][: self.capacity]
        self.history.append(winners)
        return winners
    def spotlight(self, bids: list[Bid]) -> Bid | None:
        w = self.compete(bids)
        return w[0] if w else None
