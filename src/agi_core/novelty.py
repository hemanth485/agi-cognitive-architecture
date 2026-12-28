"""Novelty / distribution-shift detection with principled abstention.

A general agent must know when it is outside its competence. Tracks feature
statistics of familiar inputs; scores new inputs by z-distance; abstains
(asks / explores) instead of confidently hallucinating when too novel.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

@dataclass
class NoveltyDetector:
    threshold: float = 3.0
    means: list[float] = field(default_factory=list)
    variances: list[float] = field(default_factory=list)
    count: int = 0
    def fit(self, samples: list[list[float]]) -> None:
        if not samples: return
        dim = len(samples[0]); self.count = len(samples)
        self.means = [sum(s[i] for s in samples)/len(samples) for i in range(dim)]
        self.variances = [max(1e-9, sum((s[i]-self.means[i])**2 for s in samples)/len(samples)) for i in range(dim)]
    def score(self, x: list[float]) -> float:
        if not self.means: return float("inf")
        return math.sqrt(sum(((x[i]-self.means[i])**2)/self.variances[i] for i in range(min(len(x),len(self.means)))))
    def decide(self, x: list[float]) -> dict:
        s = self.score(x)
        action = "act" if s <= self.threshold else "abstain_and_explore"
        return {"novelty_score": round(s,4), "threshold": self.threshold, "action": action,
                "confidence": round(1.0/(1.0+s),4)}
